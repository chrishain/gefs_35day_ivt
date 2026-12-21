# GEFS 35-day IVT

Computes Integrated Vapor Transport (IVT) from the
[dynamical.org NOAA GEFS 35-day, 0.5deg forecast](https://dynamical.org/catalog/noaa-gefs-forecast-35-day-0-5-degree-virtual/),
for every ensemble member, every 6 hours, over a North America domain, and
writes the result to NetCDF for downstream plotting. `ar_objects.py` then
detects discrete atmospheric river (AR) objects from that IVT field.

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
./.venv/bin/pip install "icechunk>=2.5" xarray "zarr>=3" netCDF4 numpy dask pystac gribberish \
    scipy scikit-image pandas cartopy matplotlib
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

## AR object detection (`ar_objects.py`)

Turns the gridded IVT field into discrete atmospheric river objects per
`(ensemble_member, lead_time)` slice, following the general approach of
Guan & Waliser (2015) and similar AR-detection literature:

1. Binary mask: `ivt >= --ivt-threshold` (default 250 kg/m/s).
2. Label 8-connected regions.
3. For each region, compute area (cos(latitude)-weighted), a skeleton-based
   length (longest shortest-path through the region's medial-axis skeleton,
   using haversine-distance edge weights — this correctly handles curved
   rivers, unlike a bounding-box length), width = area/length, aspect ratio,
   and the fraction of cells with poleward (northward) transport.
4. Keep the region only if `length_km >= --min-length-km` (2000),
   `aspect_ratio >= --min-aspect-ratio` (2.0), and
   `poleward_fraction >= --min-poleward-fraction` (0.5).
5. Kept regions get a globally unique ID written to a label raster, plus a
   row in a companion properties table (length, width, area, aspect ratio,
   max/mean IVT, a `strong` flag at `--strong-threshold`, default 500 kg/m/s,
   centroid).

```bash
./.venv/bin/python ar_objects.py --input output/gefs_ivt_na_<init_time>Z.nc
```

Outputs (derived from `--input` by default, override with `--output-raster`
/ `--output-table`):

- `<input>_ar_objects.nc`: `ar_object_id` on the same
  `(ensemble_member, lead_time, latitude, longitude)` grid as the input
  (0 = no object).
- `<input>_ar_objects.csv`: one row per kept object.

## Visualization

Two plotting scripts consume the outputs above, both using a validated
single-hue sequential blue ramp for magnitude (colorblind-safe, light->dark)
plus a cartopy Lambert Conformal map of North America (coastlines, country
and state borders).

**`plot_ivt_map.py`** -- static IVT map for one member/lead time, with AR
object boundaries overlaid in orange:

```bash
./.venv/bin/python plot_ivt_map.py \
    --input output/gefs_ivt_na_<init_time>Z.nc \
    --ar-objects output/gefs_ivt_na_<init_time>Z_ar_objects.nc \
    --member 0 --lead-hours 120
```

IVT is drawn with discrete meteorological levels (0, 50, 100, ..., 1000
kg/m/s) rather than a continuous scale -- most of a real field sits in the
0-300 range, so even spacing on a continuous scale washes the structure out
to a near-uniform pale wash; discrete bins keep the low/mid range legible
while still highlighting AR plumes as the darkest band.

**`plot_ar_probability.py`** -- ensemble AR-probability map (fraction of
members with an AR object at each gridpoint) for one lead time:

```bash
./.venv/bin/python plot_ar_probability.py \
    --ar-objects output/gefs_ivt_na_<init_time>Z_ar_objects.nc \
    --lead-hours 120
# or, probability of a *strong* AR only:
./.venv/bin/python plot_ar_probability.py \
    --ar-objects output/gefs_ivt_na_<init_time>Z_ar_objects.nc \
    --lead-hours 120 --strong-only --table output/gefs_ivt_na_<init_time>Z_ar_objects.csv
```

Gridpoints with 0% probability are left unfilled (transparent) rather than
colored with the ramp's lightest step, so "no member shows an AR here" reads
as blank map background instead of a flat colored wash.

**`plot_hovmoller.py`** -- Hovmoeller diagram (lead time x longitude) of
ensemble AR probability within a chosen latitude band, a good way to see a
lot of the 35-day forecast at once (propagation/persistence of AR activity
across the whole domain):

```bash
./.venv/bin/python plot_hovmoller.py \
    --ar-objects output/gefs_ivt_na_<init_time>Z_ar_objects.nc \
    --lat-min 30 --lat-max 55
```

For each (lead_time, longitude), probability = the fraction of members with
an AR object present at *any* latitude within `--lat-min`/`--lat-max`
(default 30-55N, a Pacific Northwest/California AR-corridor band -- pick a
band matching the region you care about, since too wide a band mixes
tropical and midlatitude signals and washes out the structure). `--lon-min`/
`--lon-max` restrict the plotted longitude range (default: the full dataset
extent). Also supports `--strong-only`/`--table` and `--cmap`.

`--mark-longitude <lon> [<lon> ...]` draws manual reference vertical lines.
`--mark-coastline` instead computes one automatically: the mean longitude of
Natural Earth coastline vertices falling inside the `--lat-min`/`--lat-max` x
plotted-longitude box (so it only picks up the coastline you actually care
about, not an unrelated one at the same latitude elsewhere in the world) --
widening the latitude band or longitude range changes which stretch of
coastline gets averaged, so a very wide box (e.g. including the Aleutians)
will pull the mean further west than a tighter one. `--coastline-lon-min`
(default -135) additionally floors which vertices count toward that average,
e.g. to exclude the Aleutians/western Alaska even if `--lon-min` is further
west.

`--start-day`/`--end-day` (default 0/15) select the plotted forecast
lead-time range in days.

**`plot_coastal_landfall.py`** -- coastal AR landfall probability: latitude
(y, position along the coast) x forecast day (x), colored by the
probability of an AR object right at the coastline (not just somewhere in a
longitude band, like the Hovmoeller):

```bash
./.venv/bin/python plot_coastal_landfall.py \
    --ar-objects output/gefs_ivt_na_<init_time>Z_ar_objects.nc \
    --lat-min 30 --lat-max 55 --lon-min -170 --lon-max -100 \
    --start-day 0 --end-day 10
```

For each latitude row in the dataset, the nearest Natural Earth coastline
vertices (within that row's grid-spacing window, subject to
`--coastline-lon-min`/`--lon-min`/`--lon-max`) give a coastal longitude; the
nearest dataset gridpoint to that longitude is the "coast point" sampled for
that row. Rows with no nearby coastline (gaps, open ocean) are left blank.
For each forecast day, per member, landfall is true if *any* six-hourly step
that day shows an AR object at the coast point; probability is the fraction
of members where that's true. Also supports `--strong-only`/`--table` and
`--cmap`.

`--mark-regions` labels the latitude axis with the US/Canadian state or
province nearest each coastal sample point (Natural Earth
`admin_1_states_provinces`, nearest-polygon match rather than strict
point-in-polygon, since a coastline vertex sits exactly on a region boundary
where inside/outside is ambiguous), with dashed horizontal lines at the
boundaries between them. `--region-countries` (default `"United States of
America,Canada"`) sets which countries' admin_1 polygons are matched
against.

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
