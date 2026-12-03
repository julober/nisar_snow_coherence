"""
Static map of the sub-pixel standard deviation of ASO snow depth, on the coherence grid.

For every ASO flight with a 3 m snow-depth GeoTIFF, the 3 m depths inside each coherence pixel (e.g. 80 m) are
reduced to one standard deviation. The per-flight maps are then averaged over the flights, giving one static
map for the landscape that can stand in for the within-pixel spread of the snow (``std_swe`` in the model
comparison). It is a spread of snow *depth* (m), not of SWE.

Outputs (same conventions as the other project cubes)
    <out-zarr>               ``std_depth`` (flight, y, x), ``std_depth_mean`` (y, x), ``n_flights`` (y, x)
    <out-tif-dir>/std_depth.tif        multiband, one band per flight (band description = ISO date)
    <out-tif-dir>/std_depth_mean.tif   the static map, averaged over the flights

How the std is computed
    The 3 m depth ``d`` and ``d**2`` are both averaged onto the coherence grid (GDAL "average" resampling,
    which ignores no-data), and std = sqrt(E[d^2] - E[d]^2). This is the population std (ddof = 0), the same
    trick the model-comparison notebook uses for the incidence angle. The fraction of 3 m pixels with valid depth
    is averaged the same way, and coherence pixels below ``--min-valid-frac`` are set to NaN so a std is never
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


def depth_std(path: Path, template: xr.DataArray, min_valid_frac: float = 0.5) -> xr.DataArray:
    """Std of the 3 m snow depth inside each template pixel (m). NaN where too little of the pixel has data."""
    depth = rioxarray.open_rasterio(path, masked=True).squeeze(drop=True)
    depth = depth.where(depth >= 0).astype('float32')  # negative = no-data (-9999); NaN already is
    avg = dict(resampling=Resampling.average)
    mean = depth.rio.reproject_match(template, **avg)
    mean_sq = (depth ** 2).rio.write_crs(depth.rio.crs).rio.reproject_match(template, **avg)
    valid = depth.notnull().astype('float32').rio.write_crs(depth.rio.crs).rio.reproject_match(template, **avg)

    std = np.sqrt((mean_sq - mean ** 2).clip(min=0)).where(valid >= min_valid_frac)
    return std.drop_vars('spatial_ref', errors='ignore').astype('float32')


def build_std_cube(template: xr.DataArray, aso_dir: str = ASO_DIR, pattern: str = PATTERN,
                   min_valid_frac: float = 0.5) -> xr.Dataset:
    """One std map per flight plus the flight-average (the static map) and the number of flights behind it."""
    dates, maps = [], []
    for date, path in find_flights(aso_dir, pattern):
        logger.info('%s: %s', date.date(), path.name)
        maps.append(depth_std(path, template, min_valid_frac))
        dates.append(date)

    # nanosecond times, because the zarr writer in this project expects datetime64[ns]
    stack = xr.concat(maps, dim=pd.DatetimeIndex(dates, name='flight').astype('datetime64[ns]'))
    cube = xr.Dataset({
        'std_depth': stack,
        'std_depth_mean': stack.mean('flight', skipna=True),
        'n_flights': (('y', 'x'), stack.notnull().sum('flight').values.astype('int16')),  # plain array: no inherited NaN fill
    })
    cube['std_depth'].attrs = {'units': 'm', 'long_name': 'std of 3 m ASO snow depth inside each pixel, per flight'}
    cube['std_depth_mean'].attrs = {'units': 'm', 'long_name': 'flight-averaged std of 3 m ASO snow depth'}
    cube = cube.rio.write_crs(template.rio.crs)
    cube.attrs = {'crs': str(template.rio.crs), 'min_valid_frac': min_valid_frac, 'source': str(aso_dir),
                  'flights': [str(d.date()) for d in dates],
                  'note': 'population std (ddof=0) of snow DEPTH, not SWE; negative depths treated as no-data'}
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

    stack = cube['std_depth'].transpose('flight', 'y', 'x').rename(flight='band')
    stack = stack.assign_coords(band=np.arange(1, len(dates) + 1)).rio.write_crs(crs)
    path = out_tif_dir / 'std_depth.tif'
    stack.rio.to_raster(path, compress='deflate')
    with rasterio.open(path, 'r+') as dst:  # label each band with its flight date
        dst.descriptions = tuple(dates)

    for name in ('std_depth_mean', 'n_flights'):
        cube[name].rio.write_crs(crs).rio.to_raster(out_tif_dir / f'{name}.tif', compress='deflate')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--template', required=True, help='Zarr whose x/y grid the output is put on (e.g. coherence_80m.zarr)')
    ap.add_argument('--aso-dir', default=ASO_DIR)
    ap.add_argument('--pattern', default=PATTERN, help='glob under --aso-dir (default: %(default)s)')
    ap.add_argument('--min-valid-frac', type=float, default=0.5,
                    help='share of 3 m pixels that must hold data for a std to be kept (default: %(default)s)')
    ap.add_argument('--epsg', type=int, default=DEFAULT_EPSG, help='fallback CRS if the template has none')
    ap.add_argument('--out-zarr', type=Path, default=Path('outputs/aso_depth_std.zarr'))
    ap.add_argument('--out-tif-dir', type=Path, default=Path('outputs/aso_depth_std'))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    cube = build_std_cube(make_template(a.template, a.epsg), a.aso_dir, a.pattern, a.min_valid_frac)
    write_cube(cube, a.out_zarr, a.out_tif_dir)
    logger.info('wrote %s and %s', a.out_zarr, a.out_tif_dir)


if __name__ == '__main__':
    main()
