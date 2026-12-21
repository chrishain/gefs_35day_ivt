#!/usr/bin/env python
"""Hovmoeller diagram of ensemble AR probability: lead time (y) vs longitude
(x), for a chosen latitude band.

For each (lead_time, longitude), probability = the fraction of ensemble
members with an AR object present at ANY latitude within --lat-min/--lat-max
(i.e. per member the latitude band is collapsed with a logical "any" first,
then averaged across members) -- the standard way these are read: "what
fraction of members show an AR crossing this longitude, in this latitude
band, at this lead time."

--start-day/--end-day (in days) select the plotted forecast lead-time range
(default 0-15). Color: single-hue sequential blue ramp (same validated
palette as the other plotting scripts) by default; pass --cmap for a
different matplotlib colormap.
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
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

PROB_CMAP = LinearSegmentedColormap.from_list(
    "prob_blue",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
COASTLINE_MARK_COLOR = "#f47230"  # categorical slot 2 (orange) -- contrasts with blue fill


def mean_coastline_longitude(lat_min, lat_max, lon_min, lon_max, resolution="50m"):
    """Mean longitude of Natural Earth coastline vertices falling inside the
    given lat/lon box. Restricting to the box (not just the latitude band)
    avoids averaging in unrelated coastlines elsewhere at the same latitude.
    """
    path = shpreader.natural_earth(resolution=resolution, category="physical", name="coastline")
    reader = shpreader.Reader(path)
    lons = []
    for geom in reader.geometries():
        parts = geom.geoms if geom.geom_type.startswith("Multi") else [geom]
        for part in parts:
            for lon, lat in part.coords:
                if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                    lons.append(lon)
    if not lons:
        return None
    return float(np.mean(lons))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ar-objects", required=True, help="AR objects NetCDF from ar_objects.py")
    p.add_argument("--lat-min", type=float, default=30.0, help="AR-corridor latitude band, south edge")
    p.add_argument("--lat-max", type=float, default=55.0, help="AR-corridor latitude band, north edge")
    p.add_argument("--lon-min", type=float, default=None, help="longitude range to plot (default: full dataset extent)")
    p.add_argument("--lon-max", type=float, default=None, help="longitude range to plot (default: full dataset extent)")
    p.add_argument("--strong-only", action="store_true", help="use only objects flagged strong in the table")
    p.add_argument("--table", default=None, help="properties CSV; required with --strong-only")
    p.add_argument(
        "--mark-longitude", type=float, nargs="+", default=None,
        help="optional reference longitude(s) to draw as vertical dashed lines",
    )
    p.add_argument(
        "--mark-coastline", action="store_true",
        help="compute and draw the mean coastline longitude within the lat/lon box "
        "(Natural Earth coastline vertices averaged over --lat-min/--lat-max x the plotted longitude range)",
    )
    p.add_argument(
        "--coastline-lon-min", type=float, default=-135.0,
        help="only consider coastline vertices east of this longitude for --mark-coastline "
        "(default -135, excludes the Aleutians/western Alaska from the average)",
    )
    p.add_argument("--start-day", type=float, default=0.0, help="forecast lead-time range to plot, in days")
    p.add_argument("--end-day", type=float, default=15.0, help="forecast lead-time range to plot, in days")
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

    lead_hours_all = ds["lead_time"].values / np.timedelta64(1, "h")
    start_hours = args.start_day * 24.0
    end_hours = args.end_day * 24.0
    lead_mask = (lead_hours_all >= start_hours) & (lead_hours_all <= end_hours)
    if not lead_mask.any():
        raise ValueError(
            f"No lead times in [{args.start_day}, {args.end_day}] days -- check the range "
            f"against the dataset's range [{lead_hours_all.min() / 24:.1f}, {lead_hours_all.max() / 24:.1f}] days."
        )

    lat_slice = slice(args.lat_max, args.lat_min)  # latitude is descending in these files
    lon_slice = slice(lon_min, lon_max)  # longitude is ascending in these files
    obj = ds["ar_object_id"].isel(lead_time=lead_mask).sel(
        latitude=lat_slice, longitude=lon_slice
    )  # (member, lead_time, latitude, longitude)
    if obj.sizes["latitude"] == 0:
        raise ValueError(
            f"No latitude rows in [{args.lat_min}, {args.lat_max}] -- check the band "
            f"against the dataset's range [{float(ds['latitude'].min())}, {float(ds['latitude'].max())}]."
        )
    if obj.sizes["longitude"] == 0:
        raise ValueError(
            f"No longitude columns in [{lon_min}, {lon_max}] -- check the range "
            f"against the dataset's range [{float(ds['longitude'].min())}, {float(ds['longitude'].max())}]."
        )

    present = obj.values > 0

    if args.strong_only:
        table_path = args.table
        if table_path is None:
            base = args.ar_objects[:-3] if args.ar_objects.endswith(".nc") else args.ar_objects
            table_path = f"{base.replace('_ar_objects', '')}_ar_objects.csv"
        df = pd.read_csv(table_path)
        strong_ids = set(df.loc[df["strong"], "object_id"].tolist())
        mask_strong = np.isin(obj.values, list(strong_ids))
        present = present & mask_strong

    lat_axis = obj.dims.index("latitude")
    member_axis = obj.dims.index("ensemble_member")
    present_any_lat = present.any(axis=lat_axis)  # collapses latitude -> (member, lead_time, longitude)
    # member_axis index is unaffected since latitude comes after it in dims
    probability_pct = 100.0 * present_any_lat.mean(axis=member_axis)  # (lead_time, longitude)
    probability_pct = np.where(probability_pct > 0, probability_pct, np.nan)

    lead_hours = obj["lead_time"].values / np.timedelta64(1, "h")
    longitude = obj["longitude"].values
    init_time = np.datetime_as_string(ds["init_time"].values, unit="h")
    n_members = ds.sizes["ensemble_member"]

    cmap = matplotlib.colormaps[args.cmap] if args.cmap else PROB_CMAP

    fig, ax = plt.subplots(figsize=(10, 8))
    mesh = ax.pcolormesh(longitude, lead_hours, probability_pct, cmap=cmap, vmin=0, vmax=100, shading="auto")
    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02)
    cbar.set_label("AR probability (% of members)")

    legend_handles = []
    if args.mark_longitude:
        for lon in args.mark_longitude:
            ax.axvline(lon, color="#666666", linestyle="--", linewidth=1.0)

    if args.mark_coastline:
        coastline_lon_min = max(lon_min, args.coastline_lon_min)
        coast_lon = mean_coastline_longitude(args.lat_min, args.lat_max, coastline_lon_min, lon_max)
        if coast_lon is None:
            print(
                f"No coastline found in [{args.lat_min}, {args.lat_max}]N x "
                f"[{coastline_lon_min}, {lon_max}]E -- skipping --mark-coastline.",
                flush=True,
            )
        else:
            print(f"Mean coastline longitude in band: {coast_lon:.2f}", flush=True)
            line = ax.axvline(coast_lon, color=COASTLINE_MARK_COLOR, linestyle="-", linewidth=1.5)
            legend_handles.append(line)
            line.set_label(f"mean coastline lon ({coast_lon:.1f}°)")

    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=9)

    ax.invert_yaxis()  # lead time increases downward, init at top
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Lead time (hours)")
    kind = "strong-AR" if args.strong_only else "AR"
    ax.set_title(
        f"GEFS ensemble {kind} probability Hovmoeller\n"
        f"{args.lat_min:.0f}-{args.lat_max:.0f}N, days {args.start_day:.0f}-{args.end_day:.0f}, "
        f"init {init_time}Z, N={n_members} members"
    )

    output_path = args.output
    if output_path is None:
        base = args.ar_objects[:-3] if args.ar_objects.endswith(".nc") else args.ar_objects
        suffix = "_strong" if args.strong_only else ""
        output_path = (
            f"{base}_hovmoller{suffix}_lat{int(args.lat_min)}-{int(args.lat_max)}"
            f"_day{int(args.start_day)}-{int(args.end_day)}.png"
        )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {output_path}")
    return output_path


if __name__ == "__main__":
    main()
