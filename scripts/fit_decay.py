"""
Fit the temporal coherence decay model per pixel over one or more track Zarr cubes, in spatial tiles, so the work
can be split over a Slurm job array.

On the cluster, submit everything in one command with the wrapper, which takes the arguments below:
    bash scripts/slurm/submit_fit_decay.sh --zarr A.zarr B.zarr --var coherence_80m --output out.zarr
(it runs --init, submits one task per tile with ``scripts/slurm/fit_decay.sbatch``, then --finalize).

Input: the ``gunw_<res>.zarr`` stores written by ``scripts/gunw_zarr.py`` (dims ``(pair, y, x)``, coords ``start``
and ``end``). With several stores (one per track) all pairs are stacked and fit together; the tracks must be on the
same x/y grid or the script stops. ``--var`` must be the name of the variable in the stores.

The date window and ``--max-days`` are applied to every track: a pair is kept if its reference start is on or after
``--start-date``, its secondary start is on or before ``--end-date`` and (if given) it spans at most ``--max-days``.

Models (``--model``, default temporal): ``temporal`` is the decay model alone; ``julia`` and ``zach`` multiply it by
a snow factor (``models.SNOW_MODELS``). Each snow model reads its inputs from files, one flag group per input:
    per-pair inputs (swe, std_swe, mean_swe): ``--<name>-zarr`` (one store per track, same order as ``--zarr``) and
        ``--<name>-var``. The stores need a (pair, y, x) variable with ``start`` / ``end`` coords on the same x/y grid;
        its pairs are matched to the coherence pairs by their dates. SWE is in mm (the change in SWE over the pair).
    static inputs (theta, std_theta, mean_theta): ``--<name>-tif``, a single-band GeoTIFF in DEGREES on the same grid
        (e.g. from ``scripts/lia.py``). ``--inc-tif`` is the same flag as ``--theta-tif``.
    julia needs swe and theta; zach needs std_swe, mean_swe, std_theta and mean_theta. Pairs with a negative SWE
    input are left out of the fit.

gamma_0 is fixed at 1 unless you pass ``--gamma-0 <value>`` (another fixed value) or ``--fit-gamma-0`` (fit it).
The julia parameters k, s0 and p are fixed at 100, 5 and 5 unless you pass ``--k <value>`` (etc.) or ``--fit-k`` (etc.);
``--k-bounds LO HI`` (etc.) sets the bounds of a fitted one.

Output: one Zarr with (y, x) maps ``tau`` (days), ``gamma_inf``, ``gamma_0``, ``nse``, ``kge`` and ``pearson_r`` (the
goodness of fit), ``n_pairs`` and ``success``, plus ``k``, ``s0`` and ``p`` for julia. ``--metrics`` (any of
tau_err gamma_inf_err gamma_0_err k_err s0_err p_err) adds the 1-sigma parameter errors. Its chunks are the tiles, so array tasks never
write the same chunk.

Steps the wrapper runs, to do by hand (use the same data/fit arguments for all three, they define which pairs are fit):
    python scripts/fit_decay.py --init --zarr A.zarr B.zarr --var coherence_80m --output out.zarr   # once, prints tiles
    python scripts/fit_decay.py --tile-index 0 --zarr A.zarr B.zarr --var coherence_80m --output out.zarr
    python scripts/fit_decay.py --finalize --output out.zarr                                         # GeoTIFFs
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
import rioxarray

# Allow `python scripts/fit_decay.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.models import (BASE_MAPS, METRICS, MODELS, SNOW_BOUNDS, SNOW_DEFAULTS, SNOW_MAPS, SNOW_METRICS,  # noqa: E402
                          SNOW_MODELS, get_taus_spatial, model_maps)

logger = logging.getLogger(__name__)

# Output variable -> dtype; all are (y, x). NaN (or 0 / False) marks pixels that have not been fit.
OUT_VARS = {**{k: 'float32' for k in BASE_MAPS}, 'n_pairs': 'int16', 'success': 'bool'}


# Every snow-model input and whether it is per pair (a Zarr store per track) or static (a GeoTIFF).
ALL_COVARIATES = {name: kind for spec in SNOW_MODELS.values() for name, kind in spec['covariates'].items()}


def is_snow(a) -> bool:
    """True if a snow model was asked for (--model julia / zach)."""
    return a.model != 'temporal'


def model_covariates(a) -> dict:
    """{name: 'pair' | 'static'} of the inputs the chosen model reads (empty for the temporal model)."""
    return dict(SNOW_MODELS[a.model]['covariates']) if is_snow(a) else {}


def out_vars(a) -> dict:
    """``OUT_VARS`` plus the snow model's parameter maps and the optional error maps asked for with --metrics."""
    return {**OUT_VARS, **{m: 'float32' for m in model_maps(a.model)}, **{m: 'float32' for m in a.metrics}}


def gamma_0_value(a):
    """The gamma_0 passed to the fit: None (fit it) with --fit-gamma-0, else the fixed value."""
    return None if a.fit_gamma_0 else a.gamma_0


def snow_value(a, name):
    """The k / s0 / p passed to the fit: None (fit it) with --fit-<name>, else the fixed value."""
    return None if getattr(a, f'fit_{name}') else getattr(a, name)


def snow_params(a) -> dict:
    """{name: fixed value or None} of the parameters of the chosen model (empty if it has none)."""
    return {n: snow_value(a, n) for n in model_maps(a.model)}


def snow_bounds(a) -> dict:
    return {n: tuple(getattr(a, f'{n}_bounds')) for n in model_maps(a.model)}


def select_pairs(ds: xr.Dataset, start_date, end_date, max_days) -> np.ndarray:
    """Positions along ``pair`` of the pairs inside the date window / temporal-baseline limit."""
    start, end = ds['start'].values, ds['end'].values
    keep = np.ones(start.shape, dtype=bool)
    if start_date is not None:
        keep &= start >= np.datetime64(start_date)
    if end_date is not None:
        # A bare end date means the whole day, so the cutoff is the start of the next day.
        keep &= end < np.datetime64(end_date) + np.timedelta64(1, 'D')
    if max_days is not None:
        keep &= (end - start) / np.timedelta64(1, 'D') <= max_days
    return np.flatnonzero(keep)


def same_grid(ds: xr.Dataset, ref: xr.Dataset) -> bool:
    return (ds['x'].shape == ref['x'].shape and ds['y'].shape == ref['y'].shape
            and np.array_equal(ds['x'].values, ref['x'].values) and np.array_equal(ds['y'].values, ref['y'].values))


def match_pairs(swe_ds: xr.Dataset, swe_var: str, start, end, store) -> xr.DataArray:
    """The ``swe_var`` pairs of ``swe_ds`` that have the given (start, end) dates, in that order. Raises if any is missing."""
    if swe_var not in swe_ds:
        raise KeyError(f'{store} has no variable {swe_var!r}; it has {list(swe_ds.data_vars)}')
    key = {(s, e): i for i, (s, e) in enumerate(zip(swe_ds['start'].values, swe_ds['end'].values))}
    missing = [(s, e) for s, e in zip(start, end) if (s, e) not in key]
    if missing:
        raise ValueError(f'{store} has no swe for {len(missing)} selected pairs, e.g. {missing[0]}')
    return swe_ds[swe_var].isel(pair=[key[(s, e)] for s, e in zip(start, end)])


def open_tracks(stores: List[Path], var: str, start_date, end_date, max_days,
                pair_covariates: Optional[Dict[str, Tuple[List[Path], str]]] = None):
    """
    Open the stores lazily and select pairs. Returns ``(das, days, grid, cov_das)``: one lazy (pair, y, x) DataArray
    per track (pairs already selected), the temporal baseline in days of all selected pairs (tracks in order), the
    first store's dataset (for x, y, crs), and ``cov_das`` = {name: [one DataArray per track]} with the pairs of each
    per-pair input matched to the same pairs in the same order (empty if none).

    pair_covariates : {name: (stores, variable)} with one store per track, in the order of ``stores``
    """
    pair_covariates = pair_covariates or {}
    for name, (cov_stores, _) in pair_covariates.items():
        if len(cov_stores) != len(stores):
            raise ValueError(f'{len(cov_stores)} --{name}-zarr stores for {len(stores)} --zarr stores: need one per track')
    das, days, first = [], [], None
    cov_das = {name: [] for name in pair_covariates}
    for k, store in enumerate(stores):
        ds = xr.open_zarr(store)
        if var not in ds:
            raise KeyError(f'{store} has no variable {var!r}; it has {list(ds.data_vars)}')
        if first is None:
            first = ds
        elif not (ds['x'].shape == first['x'].shape and ds['y'].shape == first['y'].shape
                  and np.array_equal(ds['x'].values, first['x'].values)
                  and np.array_equal(ds['y'].values, first['y'].values)):
            ds = ds.rio.reproject_match(first)
            # raise ValueError(f'{store} is not on the same x/y grid as {stores[0]}')
        idx = select_pairs(ds, start_date, end_date, max_days)
        logger.info(f'{store}: {len(idx)} of {ds.sizes["pair"]} pairs selected')
        das.append(ds[var].isel(pair=idx))
        for name, (cov_stores, cov_var) in pair_covariates.items():
            cov_ds = xr.open_zarr(cov_stores[k])
            if not same_grid(cov_ds, first):
                raise ValueError(f'{cov_stores[k]} is not on the same x/y grid as {stores[0]}')
            cov_das[name].append(match_pairs(cov_ds, cov_var, ds['start'].values[idx], ds['end'].values[idx],
                                             cov_stores[k]))
        days.append(((ds['end'].values - ds['start'].values) / np.timedelta64(1, 'D'))[idx])
    days = np.concatenate(days)
    if days.size == 0:
        raise ValueError('no pairs left after the date / max-days selection')
    return das, days, first, cov_das


def load_raster(path: Path, grid: xr.Dataset) -> np.ndarray:
    """A single-band GeoTIFF (e.g. the local incidence angle in degrees) as a (y, x) array on the grid of the stores."""
    import rioxarray  # noqa: F401
    da = xr.open_dataarray(path, engine='rasterio').squeeze(drop=True)
    if da.dims != ('y', 'x') or not same_grid(da.to_dataset(name='raster'), grid):
        raise ValueError(f'{path} is not a single-band raster on the same x/y grid as the stores')
    return da.values.astype('float64')


def cov_sources(a) -> Tuple[Dict[str, Tuple[List[Path], str]], Dict[str, Path]]:
    """The chosen model's inputs from the command line: ({per-pair name: (stores, var)}, {static name: tif path})."""
    pair, static = {}, {}
    for name, kind in model_covariates(a).items():
        if kind == 'pair':
            pair[name] = (getattr(a, f'{name}_zarr'), getattr(a, f'{name}_var'))
        else:
            static[name] = getattr(a, f'{name}_tif')
    return pair, static


def n_tiles(ny: int, nx: int, tile: int) -> int:
    return -(-ny // tile) * -(-nx // tile)


def tile_slices(index: int, ny: int, nx: int, tile: int):
    """(y slice, x slice) of tile ``index``; tiles are numbered row by row."""
    n_x = -(-nx // tile)
    iy, ix = divmod(index, n_x)
    return slice(iy * tile, min((iy + 1) * tile, ny)), slice(ix * tile, min((ix + 1) * tile, nx))


def init_output(a, days, grid) -> int:
    """Create the empty output Zarr (fixed shape and chunks) and return its number of tiles."""
    import dask.array as da
    ny, nx = grid.sizes['y'], grid.sizes['x']
    fill = {'float32': np.nan, 'int16': 0, 'bool': False}
    data = {k: (('y', 'x'), da.full((ny, nx), fill[t], dtype=t, chunks=(a.tile_size, a.tile_size)))
            for k, t in out_vars(a).items()}
    out = xr.Dataset(data, coords={'y': grid['y'].values, 'x': grid['x'].values})
    out.attrs.update(
        crs=grid.attrs.get('crs', ''), var=a.var, n_pairs_fit=int(days.size), tile_size=a.tile_size,
        stores=[str(s) for s in a.zarr], start_date=str(a.start_date), end_date=str(a.end_date),
        max_days=str(a.max_days), gamma_inf='fit' if a.gamma_inf is None else a.gamma_inf,
        gamma_0='fit' if a.fit_gamma_0 else a.gamma_0, model=a.model,
        tau_guess=a.tau_guess, tau_bounds=list(a.tau_bounds), min_pairs=a.min_pairs,
        metrics=list(a.metrics),
    )
    pair_covs, static_covs = cov_sources(a)
    out.attrs.update({f'{n}_source': f'{[str(p) for p in stores]}:{var_}' for n, (stores, var_) in pair_covs.items()},
                     **{f'{n}_source': str(path) for n, path in static_covs.items()},
                     **{n: 'fit' if v is None else v for n, v in snow_params(a).items()},
                     **{f'{n}_bounds': list(b) for n, b in snow_bounds(a).items()})
    out.to_zarr(a.output, mode='w', compute=False, consolidated=True)
    return n_tiles(ny, nx, a.tile_size)


def fit_tile(a) -> None:
    """Fit tile ``a.tile_index`` and write it into its region of the output Zarr."""
    pair_covs, static_covs = cov_sources(a)
    das, days, grid, cov_das = open_tracks(a.zarr, a.var, a.start_date, a.end_date, a.max_days, pair_covs)
    ny, nx = grid.sizes['y'], grid.sizes['x']
    total = n_tiles(ny, nx, a.tile_size)
    if not 0 <= a.tile_index < total:
        sys.exit(f'--tile-index {a.tile_index} is outside 0..{total - 1}')
    attrs = xr.open_zarr(a.output).attrs
    if attrs.get('n_pairs_fit') != days.size:  # a different pair set than at --init would mix two selections
        sys.exit(f'{days.size} pairs selected now but {attrs.get("n_pairs_fit")} at --init; '
                 'use the same arguments as --init')
    if attrs.get('model') != a.model:  # likewise a different model
        sys.exit(f'this run is the {a.model!r} model but the output was made with '
                 f'{attrs.get("model")!r} at --init; use the same arguments as --init')

    ys, xs = tile_slices(a.tile_index, ny, nx, a.tile_size)
    block = np.concatenate([da.isel(y=ys, x=xs).values for da in das], axis=0)
    logger.info(f'tile {a.tile_index}/{total - 1}: y {ys.start}:{ys.stop}, x {xs.start}:{xs.stop}, '
                f'{block.shape[0]} pairs')
    covariates = {name: np.concatenate([da.isel(y=ys, x=xs).values for da in cov_das[name]], axis=0)
                  for name in pair_covs}
    covariates.update({name: load_raster(path, grid)[ys, xs] for name, path in static_covs.items()})
    res = get_taus_spatial(block, days, tau_guess=a.tau_guess, tau_bounds=tuple(a.tau_bounds),
                           gamma_0=gamma_0_value(a), gamma_inf=a.gamma_inf, min_pairs=a.min_pairs,
                           metrics=a.metrics, model=a.model, covariates=covariates or None,
                           snow_params=snow_params(a), snow_bounds=snow_bounds(a))
    # Only data variables, no coords: a region write must not carry the full y/x index.
    xr.Dataset({k: (('y', 'x'), res[k]) for k in out_vars(a)}).to_zarr(
        a.output, region={'y': ys, 'x': xs}, consolidated=True)
    logger.info(f'tile {a.tile_index}: fit {int(res["success"].sum())} of {res["success"].size} pixels')


def finalize(output: Path) -> None:
    """Write each output map as a GeoTIFF in ``<output stem>_tifs/``."""
    import rioxarray  # noqa: F401
    ds = xr.open_zarr(output).load()
    ds = ds.rio.write_crs(ds.attrs['crs'])
    out_dir = output.with_name(output.stem + '_tifs')
    out_dir.mkdir(exist_ok=True)
    # Every variable in the Zarr, so the --metrics chosen at --init need not be repeated here.
    for k in ds.data_vars:
        da = ds[k].astype('uint8') if k == 'success' else ds[k]  # GeoTIFF has no bool type
        da.rio.to_raster(out_dir / f'{k}.tif')
    logger.info(f'wrote {len(ds.data_vars)} GeoTIFFs to {out_dir}')


def check_inputs(a, ap) -> None:
    """Stop with a clear message if the model's inputs are missing, or inputs it does not use were given."""
    needs = model_covariates(a)
    for name, kind in ALL_COVARIATES.items():
        given = (getattr(a, f'{name}_zarr') or getattr(a, f'{name}_var')) if kind == 'pair' else getattr(a, f'{name}_tif')
        if name not in needs and given:
            ap.error(f'--{name.replace("_", "-")}-* was given but --model {a.model} does not use {name}')
    for name, kind in needs.items():
        flag = f'--{name.replace("_", "-")}'
        if kind == 'pair' and not (getattr(a, f'{name}_zarr') and getattr(a, f'{name}_var')):
            ap.error(f'--model {a.model} needs {flag}-zarr and {flag}-var')
        if kind == 'static' and not getattr(a, f'{name}_tif'):
            ap.error(f'--model {a.model} needs {flag}-tif')
        if kind == 'pair' and len(getattr(a, f'{name}_zarr')) != len(a.zarr):
            ap.error(f'{len(getattr(a, f"{name}_zarr"))} {flag}-zarr stores for {len(a.zarr)} --zarr stores: need one per track')
    for n in SNOW_MAPS:
        if n not in model_maps(a.model) and getattr(a, f'fit_{n}'):
            ap.error(f'--fit-{n}: model {a.model!r} has no parameter {n}')
    bad = [m for m in a.metrics if m in SNOW_METRICS and m[:-4] not in model_maps(a.model)]
    if bad:
        ap.error(f'--metrics {" ".join(bad)}: not parameters of model {a.model!r}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('Steps')[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--init', action='store_true', help='create the output Zarr, print the number of tiles')
    mode.add_argument('--tile-index', type=int, help='fit this tile (use $SLURM_ARRAY_TASK_ID)')
    mode.add_argument('--n-tiles', action='store_true', help='print the number of tiles and exit')
    mode.add_argument('--finalize', action='store_true', help='write GeoTIFFs from the finished output Zarr')
    ap.add_argument('--zarr', nargs='+', type=Path, help='input store(s), one per track, same grid')
    ap.add_argument('--var', help='variable to fit, as named in the stores (e.g. coherence_80m)')
    ap.add_argument('--output', required=True, type=Path, help='output Zarr')
    ap.add_argument('--start-date', default=None, help='keep pairs whose reference starts on/after this (YYYY-MM-DD)')
    ap.add_argument('--end-date', default=None, help='keep pairs whose secondary starts on/before this (YYYY-MM-DD)')
    ap.add_argument('--max-days', type=float, default=None, help='keep pairs up to this many days apart')
    ap.add_argument('--gamma-inf', type=float, default=None,
                    help='fix gamma_inf at this value (default: fit it per pixel)')
    ap.add_argument('--gamma-0', type=float, default=1.0,
                    help='fix gamma_0 (coherence at zero time difference) at this value (default: %(default)s)')
    ap.add_argument('--fit-gamma-0', action='store_true', help='fit gamma_0 per pixel instead of fixing it')
    ap.add_argument('--model', choices=MODELS, default='temporal',
                    help='temporal = decay only; julia / zach = decay times a snow factor (default: %(default)s)')
    for name, kind in ALL_COVARIATES.items():  # snow-model inputs: one flag group per input (see the module docstring)
        if kind == 'pair':
            ap.add_argument(f'--{name.replace("_", "-")}-zarr', dest=f'{name}_zarr', nargs='+', type=Path, default=None,
                            help=f'snow model input {name}: store(s), one per --zarr track in the same order (needs the -var flag)')
            ap.add_argument(f'--{name.replace("_", "-")}-var', dest=f'{name}_var', default=None,
                            help=f'snow model input {name}: variable name in its stores')
        else:  # --inc-tif kept as another name of --theta-tif
            flags = [f'--{name.replace("_", "-")}-tif'] + (['--inc-tif'] if name == 'theta' else [])
            ap.add_argument(*flags, dest=f'{name}_tif', type=Path, default=None,
                            help=f'snow model input {name}: single-band GeoTIFF in degrees, on the same grid')
    for n in SNOW_MAPS:  # snow model: --k / --s0 / --p (fixed value), --fit-k / ... (fit), --k-bounds / ... (fit bounds)
        ap.add_argument(f'--{n}', type=float, default=SNOW_DEFAULTS[n],
                        help=f'julia model: fix {n} at this value (default: %(default)s)')
        ap.add_argument(f'--fit-{n}', action='store_true', help=f'julia model: fit {n} per pixel instead of fixing it')
        ap.add_argument(f'--{n}-bounds', nargs=2, type=float, default=list(SNOW_BOUNDS[n]), metavar=('LO', 'HI'),
                        help=f'julia model: bounds on {n} when fit (default: %(default)s)')
    ap.add_argument('--metrics', nargs='*', choices=METRICS, default=[],
                    help='extra output maps: the 1-sigma errors of the fitted parameters (default: none; the goodness '
                         'of fit is always written). k_err, s0_err and p_err need a model with that parameter (julia). '
                         'Give the same value at --init and for every tile.')
    ap.add_argument('--tau-guess', type=float, default=6, help='starting tau, days (default: %(default)s)')
    ap.add_argument('--tau-bounds', nargs=2, type=float, default=[0, 30], metavar=('LO', 'HI'),
                    help='bounds on tau, days (default: %(default)s)')
    ap.add_argument('--min-pairs', type=int, default=10, help='fewest valid pairs to fit a pixel (default: %(default)s)')
    ap.add_argument('--tile-size', type=int, default=256, help='tile side, pixels (default: %(default)s)')
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    if a.finalize:
        finalize(a.output)
        return
    if not a.zarr or not a.var:
        ap.error('--zarr and --var are required except with --finalize')
    check_inputs(a, ap)
    if a.tile_index is not None:
        fit_tile(a)
        return
    das, days, grid, _ = open_tracks(a.zarr, a.var, a.start_date, a.end_date, a.max_days, cov_sources(a)[0])
    if a.n_tiles:
        print(n_tiles(grid.sizes['y'], grid.sizes['x'], a.tile_size))
        return
    total = init_output(a, days, grid)
    logger.info(f'{days.size} pairs from {len(a.zarr)} track(s); output {a.output}')
    print(f'{total} tiles: submit with --array=0-{total - 1}')


if __name__ == '__main__':
    main()
