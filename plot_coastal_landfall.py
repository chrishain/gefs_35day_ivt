#!/usr/bin/env python
"""Coastal AR landfall probability: latitude (y, position along the coast)
vs forecast day (x), colored by the probability an AR object is present
right at the coastline.

Unlike plot_hovmoller.py (which averages AR presence over a whole
longitude/latitude band), this samples the AR field at the coastline itself:
for each latitude row in the dataset, the nearest Natural Earth coastline
vertices (within that row's grid-spacing window, east of
--coastline-lon-min, inside --lon-min/--lon-max) give a coastal longitude;
the nearest dataset gridpoint to that longitude is the "coast point" sampled
for that row. Rows with no nearby coastline (gaps, open ocean) are left
blank.

For each forecast day (00-24h, 24-48h, ...), per member, "landfall" is true
if ANY six-hourly step that day shows an AR object at the coast point;
probability = the fraction of members where that's true.

--mark-regions labels the latitude axis with the US/Canadian state or
province nearest each coastal sample point (Natural Earth
admin_1_states_provinces), with dashed lines at the boundaries between them.

Color: single-hue sequential blue ramp (same validated palette as the other
plotting scripts) by default; pass --cmap for a different matplotlib
colormap.
"""

from __future__ import annotations

import argparse
import os

import cartopy.io.shapereader as shpreader
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely.geometry as sgeom
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

PROB_CMAP = LinearSegmentedColormap.from_list(
    "prob_blue",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
REGION_LINE_COLOR = "#666666"


def coast_lon_by_latitude(latitudes, lat_min, lat_max, lon_min, lon_max, resolution="50m"):
    """For each value in `latitudes`, the mean longitude of Natural Earth
    coastline vertices within +/- half the latitude spacing of that row and
    inside [lon_min, lon_max]. NaN where no coastline vertex falls in a row's
    window.
    """
    path = shpreader.natural_earth(resolution=resolution, category="physical", name="coastline")
    reader = shpreader.Reader(path)
    pts_lat, pts_lon = [], []
    for geom in reader.geometries():
        parts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
        for part in parts:
            for lon, lat in part.coords:
                if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                    pts_lat.append(lat)
                    pts_lon.append(lon)
    pts_lat = np.asarray(pts_lat)
    pts_lon = np.asarray(pts_lon)

    latitudes = np.asarray(latitudes)
    if len(latitudes) > 1:
        dlat = float(np.abs(np.diff(latitudes)).mean())
    else:
        dlat = 0.5
    half = dlat / 2.0

    coast_lon = np.full(latitudes.shape, np.nan)
    for i, lat in enumerate(latitudes):
        in_row = (pts_lat >= lat - half) & (pts_lat <= lat + half)
        if in_row.any():
            coast_lon[i] = pts_lon[in_row].mean()
    return coast_lon


def regions_by_latitude(latitudes, coast_lon, countries, resolution="50m"):
    """Name (Natural Earth 'name' attribute) of the admin_1 state/province
    polygon nearest each (lat, coast_lon) point, restricted to `countries`
    (matched against the 'admin' attribute). None where coast_lon is NaN.

    Nearest-polygon (rather than strict point-in-polygon) is used because a
    coastline vertex sits exactly on a region boundary, where "inside vs.
    outside" is ambiguous; nearest distance has no such edge case.
    """
    path = shpreader.natural_earth(resolution=resolution, category="cultural", name="admin_1_states_provinces")
    reader = shpreader.Reader(path)
    candidates = [r for r in reader.records() if r.attributes.get("admin") in countries]

    names = [None] * len(latitudes)
    for i, (lat, lon) in enumerate(zip(latitudes, coast_lon)):
        if not np.isfinite(lon):
            continue
        pt = sgeom.Point(lon, lat)
        best = min(candidates, key=lambda r: r.geometry.distance(pt))
        names[i] = best.attributes.get("name")
    return names


def region_segments(latitudes, names):
    """Collapse per-row region names into contiguous (name, lat_start, lat_end)
    segments, in row order. Rows with name=None (no coastline -- a gap row,
    not a different region) are skipped rather than breaking a segment, so a
    brief gap between two rows of the *same* region doesn't split it into two
    segments with a spurious boundary line and duplicate label.
    """
    segments = []
    seg_name = None
    seg_start = None
    seg_end = None
    for lat, name in zip(latitudes, names):
        if name is None:
            continue
        if name != seg_name:
            if seg_name is not None:
                segments.append((seg_name, seg_start, seg_end))
            seg_name = name
            seg_start = lat
        seg_end = lat
    if seg_name is not None:
        segments.append((seg_name, seg_start, seg_end))
    return segments


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ar-objects", required=True, help="AR objects NetCDF from ar_objects.py")
    p.add_argument("--lat-min", type=float, default=30.0, help="coastline latitude range, south edge")
    p.add_argument("--lat-max", type=float, default=55.0, help="coastline latitude range, north edge")
    p.add_argument("--lon-min", type=float, default=None, help="longitude range to search for coastline (default: full dataset extent)")
    p.add_argument("--lon-max", type=float, default=None, help="longitude range to search for coastline (default: full dataset extent)")
    p.add_argument(
        "--coastline-lon-min", type=float, default=-135.0,
        help="only consider coastline vertices east of this longitude "
        "(default -135, excludes the Aleutians/western Alaska)",
    )
    p.add_argument("--start-day", type=float, default=0.0, help="forecast range to plot, in days")
    p.add_argument("--end-day", type=float, default=15.0, help="forecast range to plot, in days")
    p.add_argument(
        "--mark-regions", action="store_true",
        help="label the latitude axis with the US/Canadian state or province at each "
        "coastal sample point (Natural Earth admin_1_states_provinces)",
    )
    p.add_argument(
        "--region-countries", default="United States of America,Canada",
        help="comma-separated country names to match against for --mark-regions "
        "(default: 'United States of America,Canada')",
    )
    p.add_argument("--strong-only", action="store_true", help="use only objects flagged strong in the table")
    p.add_argument("--table", default=None, help="properties CSV; required with --strong-only")
    p.add_argument(
        "--cmap", default=None,
        help="matplotlib colormap name (e.g. viridis, plasma); default: validated blue ramp",
    )
    p.add_argument("-o", "--output", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    ds = xr.open_dataset(args.ar_objects)

    lon_min = args.lon_min if args.lon_min is not None else float(ds["longitude"].min())
    lon_max = args.lon_max if args.lon_max is not None else float(ds["longitude"].max())
    coastline_lon_min = max(lon_min, args.coastline_lon_min)

    lat_slice = slice(args.lat_max, args.lat_min)  # latitude is descending in these files
    obj_lat = ds["ar_object_id"].sel(latitude=lat_slice)
    latitudes = obj_lat["latitude"].values
    if len(latitudes) == 0:
        raise ValueError(
            f"No latitude rows in [{args.lat_min}, {args.lat_max}] -- check the range "
            f"against the dataset's range [{float(ds['latitude'].min())}, {float(ds['latitude'].max())}]."
        )

    print("Locating coastline per latitude row...", flush=True)
    coast_lon = coast_lon_by_latitude(latitudes, args.lat_min, args.lat_max, coastline_lon_min, lon_max)
    n_valid = int(np.isfinite(coast_lon).sum())
    print(f"  {n_valid}/{len(latitudes)} latitude rows have a nearby coastline point.", flush=True)
    if n_valid == 0:
        raise ValueError("No coastline found anywhere in the given lat/lon box.")

    region_segs = []
    if args.mark_regions:
        countries = tuple(c.strip() for c in args.region_countries.split(","))
        region_names = regions_by_latitude(latitudes, coast_lon, countries)
        region_segs = region_segments(latitudes, region_names)

    # nearest dataset gridpoint longitude for each valid row
    longitude_grid = ds["longitude"].values
    coast_lon_idx = np.full(latitudes.shape, -1, dtype=int)
    for i, lon in enumerate(coast_lon):
        if np.isfinite(lon):
            coast_lon_idx[i] = int(np.argmin(np.abs(longitude_grid - lon)))

    # day bucketing
    lead_hours_all = ds["lead_time"].values / np.timedelta64(1, "h")
    day_index_all = np.floor(lead_hours_all / 24.0).astype(int)
    start_day_i = int(np.floor(args.start_day))
    end_day_i = int(np.floor(args.end_day))
    days = np.arange(start_day_i, end_day_i + 1)

    obj = obj_lat.values  # (member, lead_time, latitude, longitude)
    present = obj > 0

    if args.strong_only:
        table_path = args.table
        if table_path is None:
            base = args.ar_objects[:-3] if args.ar_objects.endswith(".nc") else args.ar_objects
            table_path = f"{base.replace('_ar_objects', '')}_ar_objects.csv"
        df = pd.read_csv(table_path)
        strong_ids = set(df.loc[df["strong"], "object_id"].tolist())
        mask_strong = np.isin(obj, list(strong_ids))
        present = present & mask_strong

    n_members = present.shape[0]
    n_lat = len(latitudes)
    probability_pct = np.full((len(days), n_lat), np.nan)

    for di, day in enumerate(days):
        step_mask = day_index_all == day
        if not step_mask.any():
            continue
        day_present = present[:, step_mask, :, :]  # (member, steps_in_day, latitude, longitude)
        for li in range(n_lat):
            if coast_lon_idx[li] < 0:
                continue
            at_coast = day_present[:, :, li, coast_lon_idx[li]]  # (member, steps_in_day)
            landfall_any = at_coast.any(axis=1)  # (member,)
            probability_pct[di, li] = 100.0 * landfall_any.mean()

    probability_pct = probability_pct.T  # (latitude, day), for a latitude-vs-day plot
    probability_pct = np.where(probability_pct > 0, probability_pct, np.nan)

    init_time = np.datetime_as_string(ds["init_time"].values, unit="h")
    cmap = matplotlib.colormaps[args.cmap] if args.cmap else PROB_CMAP

    fig, ax = plt.subplots(figsize=(9, 8))
    mesh = ax.pcolormesh(days, latitudes, probability_pct, cmap=cmap, vmin=0, vmax=100, shading="auto")
    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02)
    cbar.set_label("AR landfall probability (% of members)")

    if region_segs:
        # boundary line at the midpoint between adjacent segments' edges;
        # outer edges of the first/last segment use the plot's own y-limits
        for i, (name, lat_start, lat_end) in enumerate(region_segs):
            if i > 0:
                prev_edge = region_segs[i - 1][2]
                boundary = (prev_edge + lat_start) / 2.0
                ax.axhline(boundary, color=REGION_LINE_COLOR, linestyle="--", linewidth=0.8, zorder=5)
            if name is not None:
                lat_center = (lat_start + lat_end) / 2.0
                ax.text(
                    -0.12, lat_center, name,
                    transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8, color=REGION_LINE_COLOR,
                )

    ax.set_xticks(days)
    ax.set_xlabel("Forecast day")
    ax.set_ylabel("Latitude (deg N)")
    kind = "strong-AR" if args.strong_only else "AR"
    ax.set_title(
        f"GEFS ensemble {kind} landfall probability\n"
        f"coastline {args.lat_min:.0f}-{args.lat_max:.0f}N, init {init_time}Z, N={n_members} members"
    )

    output_path = args.output
    if output_path is None:
        base = args.ar_objects[:-3] if args.ar_objects.endswith(".nc") else args.ar_objects
        suffix = "_strong" if args.strong_only else ""
        output_path = (
            f"{base}_landfall{suffix}_lat{int(args.lat_min)}-{int(args.lat_max)}"
            f"_day{int(args.start_day)}-{int(args.end_day)}.png"
        )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {output_path}")
    return output_path


if __name__ == "__main__":
    main()
