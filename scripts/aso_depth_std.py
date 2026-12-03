"""
Static maps of the sub-pixel spread of ASO snow depth, on the coherence grid.

For every ASO flight with a 3 m snow-depth GeoTIFF, the 3 m depths inside each coherence pixel (e.g. 80 m) are
reduced to a standard deviation, a variance and a relative variance. The per-flight maps are then averaged over
the flights, giving static maps for the landscape that can stand in for the within-pixel spread of the snow
(``std_swe`` in the model comparison). These are spreads of snow *depth*, not of SWE.

Variables (per flight have dim ``flight``; the ``_mean`` versions are averaged over the flights, dims (y, x))
    mean_depth       m    mean 3 m depth inside the pixel (per flight only, for checking)
    std_depth        m    standard deviation
    var_depth        m^2  variance
    rel_var_depth    -    variance / mean^2 = (std / mean)^2, the squared coefficient of variation. Scaling
                          all depths by a constant leaves it unchanged, so it does not depend on how deep the
                          snow is. Set to NaN where the mean depth is below ``--min-mean-depth`` (it blows up as
                          the mean goes to 0).
    n_flights        -    number of flights behind the static maps

Outputs (same conventions as the other project cubes)
    <out-zarr>               all variables above (per flight and ``_mean``)
    <out-tif-dir>/<var>.tif  multiband per-flight variables (band description = ISO date); the ``_mean`` maps
                             and ``n_flights`` are single band

How the spread is computed
    The 3 m depth ``d`` and ``d**2`` are both averaged onto the coherence grid (GDAL "average" resampling,
    which ignores no-data), and var = E[d^2] - E[d]^2 (population variance, ddof = 0), the same trick the
    model-comparison notebook uses for the incidence angle. The fraction of 3 m pixels with valid depth is
    averaged the same way, and coherence pixels below ``--min-valid-frac`` are set to NaN so a spread is never
    built from a few edge pixels.

Assumptions
    - Zeros are real (no snow) and are kept; NaN and any negative value (the -9999 no-data of most flights) are
      treated as no-data.
    - The flight date is read from the file name (e.g. ``..._2026Mar18_snowdepth_3m.tif``).

Example
    python scripts/aso_depth_std.py --template data/nisar/zarrs/track019_frame021/coherence_80m.zarr
"""
import argparse
import logging
import re
import shutil
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import rasterio
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from rasterio.enums import Resampling

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore', message='.*does not have a Zarr V3 specification.*')
warnings.filterwarnings('ignore', message='.*Consolidated metadata is currently not part.*')

ASO_DIR = 'data/aso'
PATTERN = 'er_*/**/*snowdepth_3m.tif'
DEFAULT_EPSG = 32613  # UTM 13N, the CRS of every ASO file here; only used if the template has none
_DATE = re.compile(r'(\d{4})([A-Z][a-z]{2})(\d{2})')


def find_flights(aso_dir: str = ASO_DIR, pattern: str = PATTERN) -> List[Tuple[pd.Timestamp, Path]]:
    """All 3 m snow-depth files as (flight date, path), sorted by date. The date comes from the file name."""
    flights = []
    for f in Path(aso_dir).glob(pattern):
        m = _DATE.search(f.name)
        if m is None:
            logger.warning('no date in file name, skipping %s', f)
            continue
        flights.append((pd.to_datetime(''.join(m.groups()), format='%Y%b%d'), f))
    if not flights:
        raise FileNotFoundError(f'no files match {Path(aso_dir) / pattern}')
    return sorted(flights)


def make_template(template_zarr: str, epsg: int = DEFAULT_EPSG) -> xr.DataArray:
    """Empty (y, x) DataArray on the grid of a project Zarr (its x/y pixel centres), with a CRS."""
    ds = xr.open_zarr(template_zarr, consolidated=False)
    crs = ds.rio.crs or ds.attrs.get('crs') or f'EPSG:{epsg}'
    tmpl = xr.DataArray(np.zeros((ds.sizes['y'], ds.sizes['x']), dtype='float32'),
                        coords={'y': ds['y'].values, 'x': ds['x'].values}, dims=('y', 'x'))
    return tmpl.rio.write_crs(crs)


PER_FLIGHT = ('mean_depth', 'std_depth', 'var_depth', 'rel_var_depth')
STATIC = ('std_depth', 'var_depth', 'rel_var_depth')  # averaged over the flights into ``<name>_mean``
UNITS = {'mean_depth': 'm', 'std_depth': 'm', 'var_depth': 'm2', 'rel_var_depth': '1'}


def depth_stats(path: Path, template: xr.DataArray, min_valid_frac: float = 0.5,
                min_mean_depth: float = 0.1) -> xr.Dataset:
    """
    Mean, std, variance and relative variance of the 3 m snow depth inside each template pixel.

    Everything is NaN where too little of the pixel has data; the relative variance is also NaN where the mean
    depth is below ``min_mean_depth`` (m).
    """
    depth = rioxarray.open_rasterio(path, masked=True).squeeze(drop=True)
    depth = depth.where(depth >= 0).astype('float32')  # negative = no-data (-9999); NaN already is
    avg = dict(resampling=Resampling.average)
    mean = depth.rio.reproject_match(template, **avg)
    mean_sq = (depth ** 2).rio.write_crs(depth.rio.crs).rio.reproject_match(template, **avg)
    valid = depth.notnull().astype('float32').rio.write_crs(depth.rio.crs).rio.reproject_match(template, **avg)

    enough = valid >= min_valid_frac
    var = (mean_sq - mean ** 2).clip(min=0).where(enough)
    out = xr.Dataset({
        'mean_depth': mean.where(enough),
        'std_depth': np.sqrt(var),
        'var_depth': var,
        'rel_var_depth': (var / mean ** 2).where(mean >= min_mean_depth),
    })
    return out.drop_vars('spatial_ref', errors='ignore').astype('float32')


def build_std_cube(template: xr.DataArray, aso_dir: str = ASO_DIR, pattern: str = PATTERN,
                   min_valid_frac: float = 0.5, min_mean_depth: float = 0.1) -> xr.Dataset:
    """Per-flight maps, their flight-averages (the static maps) and the number of flights behind them."""
    dates, flights = [], []
    for date, path in find_flights(aso_dir, pattern):
        logger.info('%s: %s', date.date(), path.name)
        flights.append(depth_stats(path, template, min_valid_frac, min_mean_depth))
        dates.append(date)

    # nanosecond times, because the zarr writer in this project expects datetime64[ns]
    stack = xr.concat(flights, dim=pd.DatetimeIndex(dates, name='flight').astype('datetime64[ns]'))
    cube = stack[list(PER_FLIGHT)]
    for name in STATIC:
        cube[f'{name}_mean'] = stack[name].mean('flight', skipna=True)
    # plain array: no inherited NaN fill, which the int16 zarr writer rejects
    cube['n_flights'] = (('y', 'x'), stack['std_depth'].notnull().sum('flight').values.astype('int16'))
    for name in PER_FLIGHT:
        cube[name].attrs = {'units': UNITS[name], 'long_name': f'{name} of 3 m ASO snow depth inside each pixel, per flight'}
    for name in STATIC:
        cube[f'{name}_mean'].attrs = {'units': UNITS[name], 'long_name': f'flight-averaged {name}'}

    cube = cube.rio.write_crs(template.rio.crs)
    cube.attrs = {'crs': str(template.rio.crs), 'min_valid_frac': min_valid_frac, 'min_mean_depth': min_mean_depth,
                  'source': str(aso_dir), 'flights': [str(d.date()) for d in dates],
                  'note': 'population (ddof=0) spread of snow DEPTH, not SWE; negative depths treated as no-data; '
                          'rel_var_depth = var / mean^2'}
    return cube


def write_cube(cube: xr.Dataset, out_zarr: Path, out_tif_dir: Path) -> None:
    """Write the cube to Zarr and to GeoTIFFs (see the module docstring)."""
    out_zarr, out_tif_dir = Path(out_zarr), Path(out_tif_dir)
    for p in (out_zarr, out_tif_dir):
        if p.exists():
            shutil.rmtree(p)
    out_zarr.parent.mkdir(parents=True, exist_ok=True)
    cube.to_zarr(out_zarr, mode='w', consolidated=True)

    out_tif_dir.mkdir(parents=True)
    crs = cube.rio.crs
    dates = pd.DatetimeIndex(cube['flight'].values).strftime('%Y-%m-%d').tolist()

    for name in PER_FLIGHT:  # one multiband GeoTIFF per variable, one band per flight
        stack = cube[name].transpose('flight', 'y', 'x').rename(flight='band')
        stack = stack.assign_coords(band=np.arange(1, len(dates) + 1)).rio.write_crs(crs)
        path = out_tif_dir / f'{name}.tif'
        stack.rio.to_raster(path, compress='deflate')
        with rasterio.open(path, 'r+') as dst:  # label each band with its flight date
            dst.descriptions = tuple(dates)

    for name in [f'{n}_mean' for n in STATIC] + ['n_flights']:
        cube[name].rio.write_crs(crs).rio.to_raster(out_tif_dir / f'{name}.tif', compress='deflate')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--template', required=True, help='Zarr whose x/y grid the output is put on (e.g. coherence_80m.zarr)')
    ap.add_argument('--aso-dir', default=ASO_DIR)
    ap.add_argument('--pattern', default=PATTERN, help='glob under --aso-dir (default: %(default)s)')
    ap.add_argument('--min-valid-frac', type=float, default=0.5,
                    help='share of 3 m pixels that must hold data for a spread to be kept (default: %(default)s)')
    ap.add_argument('--min-mean-depth', type=float, default=0.1,
                    help='relative variance is NaN where the mean depth (m) is below this (default: %(default)s)')
    ap.add_argument('--epsg', type=int, default=DEFAULT_EPSG, help='fallback CRS if the template has none')
    ap.add_argument('--out-zarr', type=Path, default=Path('outputs/aso_depth_std.zarr'))
    ap.add_argument('--out-tif-dir', type=Path, default=Path('outputs/aso_depth_std'))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    cube = build_std_cube(make_template(a.template, a.epsg), a.aso_dir, a.pattern, a.min_valid_frac, a.min_mean_depth)
    write_cube(cube, a.out_zarr, a.out_tif_dir)
    logger.info('wrote %s and %s', a.out_zarr, a.out_tif_dir)


if __name__ == '__main__':
    main()
