#!/usr/bin/env python
"""Static map of IVT for one ensemble member / lead time, with AR object
outlines overlaid (if an --ar-objects file is given).

Color: single-hue sequential blue ramp (validated per the project's data-viz
palette: light->dark, colorblind-safe) for the IVT magnitude, with AR object
boundaries drawn in a contrasting orange so the overlay reads distinctly from
the fill. Pass --cmap to use a different matplotlib colormap instead.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D

# Validated sequential blue ramp (steps 100-700), light->dark.
_IVT_RAMP_COLORS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
AR_OUTLINE_COLOR = "#f47230"  # categorical slot 2 (orange) -- contrasts with blue fill

# Discrete meteorological IVT levels (kg m-1 s-1). Most of a real field sits
# in the 0-300 range, so even spacing on a continuous 0-vmax scale washes
# everything but the strongest plumes out to a near-uniform pale wash;
# discrete bins fix that by giving the low/mid range its own color steps.
IVT_LEVELS = [0, 50, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="IVT NetCDF from compute_ivt.py")
    p.add_argument("--ar-objects", default=None, help="AR objects NetCDF from ar_objects.py")
    p.add_argument("--member", type=int, default=0)
    p.add_argument("--lead-hours", type=float, default=0.0)
    p.add_argument(
        "--levels", type=float, nargs="+", default=None,
        help="discrete IVT contour levels, kg m-1 s-1 (default: standard AR levels)",
    )
    p.add_argument(
        "--cmap", default=None,
        help="matplotlib colormap name (e.g. viridis, plasma); default: validated blue ramp",
    )
    p.add_argument("-o", "--output", default=None)
    return p


def build_ivt_cmap(cmap_name, n_bins):
    """Return a discrete (n_bins-color) colormap plus its "over" color.

    With no --cmap, use the validated single-hue blue ramp. With --cmap, resample
    the named matplotlib colormap into n_bins discrete steps instead.
    """
    if cmap_name is None:
        cmap = LinearSegmentedColormap.from_list("ivt_blue", _IVT_RAMP_COLORS, N=n_bins)
        over_color = _IVT_RAMP_COLORS[-1]
    else:
        cmap = matplotlib.colormaps[cmap_name].resampled(n_bins)
        over_color = cmap(1.0)
    cmap.set_under("#ffffff")
    cmap.set_over(over_color)
    return cmap


def main(argv=None):
    args = build_parser().parse_args(argv)

    ds = xr.open_dataset(args.input)
    lead_hours_all = ds["lead_time"].values / np.timedelta64(1, "h")
    li = int(np.argmin(np.abs(lead_hours_all - args.lead_hours)))
    lead_hours = float(lead_hours_all[li])

    ivt = ds["ivt"].isel(ensemble_member=args.member, lead_time=li)
    valid_time = np.datetime_as_string(ds["valid_time"].values[li], unit="h")
    init_time = np.datetime_as_string(ds["init_time"].values, unit="h")
    member = int(ds["ensemble_member"].values[args.member])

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

    levels = args.levels or IVT_LEVELS
    cmap = build_ivt_cmap(args.cmap, len(levels) - 1)
    norm = BoundaryNorm(levels, ncolors=cmap.N)

    mesh = ax.pcolormesh(
        ds["longitude"], ds["latitude"], ivt,
        transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, zorder=1,
    )
    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", shrink=0.75, extend="max", pad=0.02, ticks=levels)
    cbar.set_label("IVT (kg m$^{-1}$ s$^{-1}$)")

    legend_handles = []
    if args.ar_objects:
        ds_ar = xr.open_dataset(args.ar_objects)
        obj = ds_ar["ar_object_id"].isel(ensemble_member=args.member, lead_time=li).values
        ax.contour(
            ds_ar["longitude"], ds_ar["latitude"], (obj > 0).astype(float),
            levels=[0.5], colors=[AR_OUTLINE_COLOR], linewidths=2.0,
            transform=ccrs.PlateCarree(), zorder=4,
        )
        legend_handles.append(Line2D([0], [0], color=AR_OUTLINE_COLOR, lw=2, label="AR object boundary"))

    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower left", frameon=True, fontsize=9)

    ax.set_title(f"GEFS IVT -- member {member}, valid {valid_time}Z (init {init_time}Z, +{lead_hours:.0f}h)")

    output_path = args.output
    if output_path is None:
        base = args.input[:-3] if args.input.endswith(".nc") else args.input
        output_path = f"{base}_map_m{member}_h{int(lead_hours):03d}.png"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {output_path}")
    return output_path


if __name__ == "__main__":
    main()
