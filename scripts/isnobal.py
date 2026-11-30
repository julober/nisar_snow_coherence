"""
Build a daily iSnobal datacube (Zarr + GeoTIFFs) for the full time series.

iSnobal writes one ``snow.nc`` per run folder (e.g. ``run20260227/snow.nc``), each holding a short stretch of
timesteps. This script finds all of them, keeps one snapshot per calendar day, and stacks them into

    <out-zarr>              dims (time, y, x), one variable per entry in VARIABLES (plus derived ``swe``)
    <out-tif-dir>/<var>.tif multiband GeoTIFF per variable, one band per date (band description = ISO date)

Conventions (same as the other project cubes):
    time  daily, normalised to midnight, timezone-naive, left exactly as iSnobal wrote it (no UTC shift)
    x, y  pixel-center UTM coordinates; CRS in ``ds.attrs['crs']`` and in the ``projection`` coordinate

Edit ``VARIABLES`` below (or pass ``--variables``) to choose which iSnobal fields go in the cube.
``swe`` is derived (thickness * snow_density, kg m-2 = mm w.e.); list it in VARIABLES to include it.

Example
-------
    python scripts/isnobal.py --max-days 5            # quick test
    python scripts/isnobal.py --variables thickness snow_density swe temp_surf --overwrite
"""
import argparse
import logging
import shutil
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

logger = logging.getLogger(__name__)
# Same Zarr v3 warnings silenced as in gunw_zarr.py; the stores still read back fine with xarray.
warnings.filterwarnings('ignore', message='.*does not have a Zarr V3 specification.*')
warnings.filterwarnings('ignore', message='.*Consolidated metadata is currently not part.*')

ISNOBAL_DIR = '/bsushare/hpmarshall-shared/ERW_2026/model_out/erw/wy2026/with_spinup/'
PATTERN = 'run*/snow.nc'
# EDIT ME: variables in the datacube. Any snow.nc variable works (thickness, snow_density, specific_mass,
# liquid_water, temp_surf, temp_lower, temp_snowcover, thickness_lower, water_saturation) plus derived ones.
VARIABLES = ['thickness', 'snow_density', 'swe']
# Derived variable -> (inputs, function, attrs). swe = thickness [m] * density [kg m-3] = kg m-2 (= mm w.e.)
DERIVED = {
    'swe': (('thickness', 'snow_density'), lambda a, b: a * b,
            {'long_name': 'snow water equivalent', 'units': 'kg m-2'}),
}
DEFAULT_EPSG = 32613  # UTM 13N; assumed from x ~ 3.1e5, y ~ 4.3e6. Only used if the file has no parseable CRS.


def find_files(isnobal_dir: str, pattern: str = PATTERN) -> List[Path]:
    """All matching iSnobal files in sorted order (later files win when timesteps overlap)."""
    files = sorted(Path(isnobal_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f'no files match {Path(isnobal_dir) / pattern}')
    return files


def _read_crs(ds: xr.Dataset, epsg: int):
    """CRS from the file's CF ``projection`` variable if rioxarray can parse it, else EPSG:``epsg``."""
    try:
        crs = ds.rio.write_crs(ds['projection'].attrs.get('spatial_ref') or ds['projection'].attrs).rio.crs
        if crs is not None:
            return crs
    except Exception:  # noqa: BLE001 - any parse failure just means we use the fallback
        pass
    logger.warning('no parseable CRS in file; using EPSG:%s', epsg)
    return f'EPSG:{epsg}'


def build_isnobal_cube(
    isnobal_dir: str = ISNOBAL_DIR,
    pattern: str = PATTERN,
    variables: Sequence[str] = VARIABLES,
    snapshot_hour: float = 0,
    tolerance_hours: float = 12,
    epsg: int = DEFAULT_EPSG,
    max_days: Optional[int] = None,
) -> xr.Dataset:
    """
    Stack one snapshot per day from every matching iSnobal file into a (time, y, x) Dataset.

    snapshot_hour : hour of day (as written in the file) whose nearest timestep is kept for each day
    tolerance_hours : a day is skipped if no timestep lies within this many hours of the snapshot
    max_days : stop after this many days (for quick tests)
    """
    # Work out which raw variables must be read, including inputs of derived variables.
    raw = [v for v in variables if v not in DERIVED]
    for v in variables:
        if v in DERIVED:
            raw += [i for i in DERIVED[v][0] if i not in raw]

    tol = pd.Timedelta(hours=tolerance_hours)
    pieces, crs = [], None
    for f in find_files(isnobal_dir, pattern):
        with xr.open_dataset(f) as ds:
            if crs is None:
                crs = _read_crs(ds, epsg)
            sub = ds[raw]
            times = pd.DatetimeIndex(sub.time.values)
            # For each calendar day in this file pick the timestep nearest the snapshot hour.
            keep = []
            for day in times.normalize().unique():
                target = day + pd.Timedelta(hours=snapshot_hour)
                i = int(np.abs(times - target).argmin())
                if abs(times[i] - target) <= tol:
                    keep.append((day, i))
                else:
                    logger.warning('%s: no timestep within %s of %s; skipping', f.name, tol, target)
            if not keep:
                continue
            sub = sub.isel(time=[i for _, i in keep]).load()
            sub = sub.assign_coords(time=[d for d, _ in keep])  # normalise to the calendar day
            pieces.append(sub)
        logger.info('%s: %d day(s)', f, len(keep))

    if not pieces:
        raise ValueError('no usable timesteps found')
    cube = xr.concat(pieces, dim='time')
    # Overlapping runs repeat days: keep the last occurrence (latest file), then sort by time.
    _, last = np.unique(cube.time.values[::-1], return_index=True)
    cube = cube.isel(time=len(cube.time) - 1 - last).sortby('time')
    if max_days:
        cube = cube.isel(time=slice(max_days))

    for name in variables:
        if name in DERIVED:
            ins, fn, attrs = DERIVED[name]
            cube[name] = fn(*(cube[i] for i in ins)).astype('float32')
            cube[name].attrs = dict(attrs)
    cube = cube[list(variables)]  # drop helper inputs that were not requested, in requested order

    cube = cube.drop_vars('projection', errors='ignore').rio.write_crs(crs)
    cube.attrs = {
        'crs': str(cube.rio.crs),
        'source_dir': str(isnobal_dir),
        'pattern': pattern,
        'snapshot_hour': snapshot_hour,
        'time_note': 'daily snapshot, times as written by iSnobal (no timezone shift applied)',
        'created': datetime.now().isoformat(timespec='seconds'),
    }
    logger.info('cube: %s, %s to %s', dict(cube.sizes), cube.time.values[0], cube.time.values[-1])
    return cube


def write_cube(ds: xr.Dataset, out_zarr: Path, out_tif_dir: Optional[Path] = None, overwrite: bool = False) -> None:
    """Write the cube to Zarr (consolidated) and, if ``out_tif_dir`` is given, one multiband GeoTIFF per variable."""
    out_zarr = Path(out_zarr)
    if out_zarr.exists():
        if not overwrite:
            raise FileExistsError(f'{out_zarr} exists; pass overwrite=True / --overwrite')
        shutil.rmtree(out_zarr)
    out_zarr.parent.mkdir(parents=True, exist_ok=True)

    ds = ds.copy()
    # Fixed time encoding, as in gunw_zarr.py, so the store is stable across rebuilds.
    ds['time'].encoding.update(units='nanoseconds since 1970-01-01', calendar='proleptic_gregorian', dtype='int64')
    ny, nx = ds.sizes['y'], ds.sizes['x']
    for v in ds.data_vars:
        ds[v].encoding['chunks'] = (1, min(256, ny), min(256, nx))
    ds.to_zarr(out_zarr, mode='w', consolidated=True)
    logger.info('wrote %s', out_zarr)

    if out_tif_dir is not None:
        out_tif_dir = Path(out_tif_dir)
        out_tif_dir.mkdir(parents=True, exist_ok=True)
        dates = pd.DatetimeIndex(ds.time.values).strftime('%Y-%m-%d').tolist()
        for v in ds.data_vars:
            da = ds[v].transpose('time', 'y', 'x').rio.write_crs(ds.rio.crs)
            da = da.rename(time='band').assign_coords(band=np.arange(1, len(dates) + 1))
            path = out_tif_dir / f'{v}.tif'
            da.rio.to_raster(path, bigtiff='YES', compress='deflate')
            # Label each band with its date so the GeoTIFF is self-describing in QGIS/rasterio.
            import rasterio
            with rasterio.open(path, 'r+') as dst:
                dst.descriptions = tuple(dates)
        logger.info('wrote %d GeoTIFFs to %s', len(ds.data_vars), out_tif_dir)


def open_cube(path: Path) -> xr.Dataset:
    """Open a cube written by write_cube. Zarr drops the scalar ``spatial_ref`` coord status, so restore it."""
    return xr.open_zarr(path).set_coords('spatial_ref')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--isnobal-dir', default=ISNOBAL_DIR)
    ap.add_argument('--pattern', default=PATTERN, help='glob under --isnobal-dir (default: %(default)s)')
    ap.add_argument('--variables', nargs='+', default=VARIABLES, help='default: %(default)s')
    ap.add_argument('--snapshot-hour', type=float, default=0, help='hour of day to keep (default: %(default)s)')
    ap.add_argument('--tolerance-hours', type=float, default=12)
    ap.add_argument('--epsg', type=int, default=DEFAULT_EPSG, help='fallback CRS if the file has none')
    ap.add_argument('--out-zarr', type=Path, default=Path('outputs/isnobal_daily.zarr'))
    ap.add_argument('--out-tif-dir', type=Path, default=Path('outputs/isnobal_daily'))
    ap.add_argument('--max-days', type=int, default=None, help='only the first N days (quick test)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    cube = build_isnobal_cube(a.isnobal_dir, a.pattern, a.variables, a.snapshot_hour, a.tolerance_hours,
                              a.epsg, a.max_days)
    write_cube(cube, a.out_zarr, a.out_tif_dir, a.overwrite)


if __name__ == '__main__':
    main()
