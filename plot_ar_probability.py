#!/usr/bin/env python
"""Ensemble AR-probability map: fraction of GEFS members showing an AR
object at each gridpoint, for one lead time.

Color: single-hue sequential blue ramp (same validated palette as
plot_ivt_map.py) since probability is itself a magnitude being encoded
sequentially.
"""

from __future__ import annotations

import argparse
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

PROB_CMAP = LinearSegmentedColormap.from_list(
    "prob_blue",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ar-objects", required=True, help="AR objects NetCDF from ar_objects.py")
    p.add_argument("--lead-hours", type=float, default=0.0)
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
    lead_hours_all = ds["lead_time"].values / np.timedelta64(1, "h")
    li = int(np.argmin(np.abs(lead_hours_all - args.lead_hours)))
    lead_hours = float(lead_hours_all[li])

    obj = ds["ar_object_id"].isel(lead_time=li).values  # (member, lat, lon)
    present = obj > 0

    if args.strong_only:
        import pandas as pd

        table_path = args.table
        if table_path is None:
            base = args.ar_objects[:-3] if args.ar_objects.endswith(".nc") else args.ar_objects
            table_path = f"{base.replace('_ar_objects', '')}_ar_objects.csv"
        df = pd.read_csv(table_path)
        strong_ids = set(df.loc[df["strong"], "object_id"].tolist())
        mask_strong = np.isin(obj, list(strong_ids))
        present = present & mask_strong

    n_members = present.shape[0]
    probability_pct = 100.0 * present.sum(axis=0) / n_members
    # mask true zeros so "no member shows an AR here" reads as blank map
    # background rather than a flat pale wash from the ramp's lightest step
    probability_pct = np.where(probability_pct > 0, probability_pct, np.nan)

    valid_time = np.datetime_as_string(ds["valid_time"].values[li], unit="h")
    init_time = np.datetime_as_string(ds["init_time"].values, unit="h")

    fig = plt.figure(figsize=(10, 7))
    proj = ccrs.LambertConformal(central_longitude=-100, central_latitude=40, standard_parallels=(30, 60))
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_extent(
        [float(ds["longitude"].min()), float(ds["longitude"].max()),
         float(ds["latitude"].min()), float(ds["latitude"].max())],
        crs=ccrs.PlateCarree(),
    )
    ax.add_feature(cfeature.LAND, facecolor="#efefef", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#ffffff", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6, zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, zorder=3)
    ax.add_feature(cfeature.STATES, linewidth=0.3, zorder=3)

    cmap = matplotlib.colormaps[args.cmap] if args.cmap else PROB_CMAP
    mesh = ax.pcolormesh(
        ds["longitude"], ds["latitude"], probability_pct,
        transform=ccrs.PlateCarree(), cmap=cmap, vmin=0, vmax=100, zorder=1,
    )
    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", shrink=0.75, pad=0.02)
    cbar.set_label("AR probability (% of members)")

    kind = "strong-AR" if args.strong_only else "AR"
    ax.set_title(
        f"GEFS ensemble {kind} probability -- valid {valid_time}Z "
        f"(init {init_time}Z, +{lead_hours:.0f}h), N={n_members} members"
    )

    output_path = args.output
    if output_path is None:
        base = args.ar_objects[:-3] if args.ar_objects.endswith(".nc") else args.ar_objects
        suffix = "_strong" if args.strong_only else ""
        output_path = f"{base}_prob{suffix}_h{int(lead_hours):03d}.png"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {output_path}")
    return output_path


if __name__ == "__main__":
    main()
