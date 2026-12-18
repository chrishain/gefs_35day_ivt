# GEFS 35-day IVT

Computes Integrated Vapor Transport (IVT) from the
[dynamical.org NOAA GEFS 35-day, 0.5deg forecast](https://dynamical.org/catalog/noaa-gefs-forecast-35-day-0-5-degree-virtual/),
for every ensemble member, every 6 hours, over a North America domain, and
writes the result to NetCDF for downstream plotting.

## Methodology

`IVT_x = (1/g) * integral(specific_humidity * wind_x dp)` from the surface up
to a configurable top pressure (default 300 hPa, the standard
atmospheric-river/IVT convention), with `IVT = sqrt(IVT_u**2 + IVT_v**2)` in
`kg m-1 s-1`.

Pressure levels below the local surface are handled by clipping each level's
pressure to `min(level_pressure, surface_pressure)` before integrating with
the trapezoidal rule, so sub-surface levels contribute a zero-width segment
while the lowest still-valid level is implicitly held constant down to the
real surface.

Each ensemble member is fetched and reduced independently, in parallel (up to
`--concurrency` members at once), so peak memory stays bounded instead of
holding the whole ensemble's raw humidity/wind data at once.

## Setup

Requires Python >= 3.12 (needed by `icechunk>=2.5`, which is required to read
this dataset's icechunk v2 repository format).

```bash
python3.12 -m venv .venv
./.venv/bin/pip install "icechunk>=2.5" xarray "zarr>=3" netCDF4 numpy dask pystac gribberish
```

## Usage

```bash
./.venv/bin/python compute_ivt.py
```

By default this computes IVT for the latest available forecast init time,
all 31 ensemble members, every 6 hours out to the full 35-day (840h) lead
time, surface to 300 hPa, over a North America box (5-75N, 170-50W), writing
to `output/gefs_ivt_na_<init_time>Z.nc`.

Useful flags:

| Flag | Default | Description |
|---|---|---|
| `--init-time` | `latest` | `YYYY-MM-DD` or `YYYY-MM-DDTHH`, or `latest` |
| `--members` | `all` | `all` or a comma list, e.g. `0,1,2` |
| `--max-lead-hours` | `840` | Cap on forecast lead time |
| `--top-hpa` | `300` | Top pressure for the vertical integral |
| `--lat-min/--lat-max` | `5` / `75` | North America latitude box |
| `--lon-min/--lon-max` | `-170` / `-50` | North America longitude box |
| `-o/--output` | auto | Output NetCDF path |
| `--concurrency` | `4` | Ensemble members fetched/processed in parallel |

For a quick smoke test before a full run:

```bash
./.venv/bin/python compute_ivt.py --members 0,1 --max-lead-hours 24 --concurrency 2 -o output/test.nc
```

## Cost/performance notes

The dataset is a virtual zarr store where every
`(init_time, ensemble_member, lead_time, pressure_level)` combination is its
own chunk (one decoded GRIB2 message). Spatial subsetting to North America
does **not** reduce the number of remote reads, since each chunk already
covers the full global grid. A full run (31 members x ~141 six-hourly steps
x 17 levels x 3 variables) is on the order of 200k+ individual remote reads
and can take on the order of an hour depending on concurrency and network
throughput; running it as a background job is recommended.

## License / attribution

Source data: NOAA NWS NCEP GEFS data processed by dynamical.org from NOAA
Open Data Dissemination archives, distributed under CC BY 4.0. See
https://dynamical.org/catalog/noaa-gefs-forecast-35-day-0-5-degree-virtual/.
