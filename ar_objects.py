#!/usr/bin/env python
"""Detect atmospheric river (AR) objects from a GEFS IVT NetCDF produced by
compute_ivt.py.

Algorithm, per (ensemble_member, lead_time) 2-D slice, following the general
approach of Guan & Waliser (2015) and similar AR-detection literature:

1. Binary mask: ivt >= --ivt-threshold (default 250 kg/m/s).
2. Label 8-connected regions (scipy.ndimage.label).
3. For each labeled region, compute:
   - area_km2: area-weighted cell sum (accounts for cos(latitude) shrinkage).
   - length_km: skeletonize the region, build a graph over skeleton pixels
     with haversine-distance edge weights, and take the longest
     shortest-path (double-sweep) through its largest connected component.
     This approximates the medial-axis path length and handles curved
     rivers, unlike a bounding-box/straight-line length.
   - width_km = area_km2 / length_km (standard AR-literature definition).
   - aspect_ratio = length_km / width_km.
   - poleward_fraction: fraction of cells with ivt_v > 0 (northward, i.e.
     poleward for this all-Northern-Hemisphere domain).
   - max_ivt, mean_ivt; strong = max_ivt >= --strong-threshold (default 500).
4. Keep the region only if length_km >= --min-length-km (2000),
   aspect_ratio >= --min-aspect-ratio (2.0), and
   poleward_fraction >= --min-poleward-fraction (0.5).
5. Kept regions get a globally unique integer ID written into a label
   raster; a companion CSV holds one row of properties per kept object.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from skimage.morphology import skeletonize

EARTH_RADIUS_KM = 6371.0
DEG2RAD = np.pi / 180.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.asarray(x) * DEG2RAD for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def cell_area_km2(latitude, dlat_deg, dlon_deg):
    """Approximate area (km^2) of a dlat x dlon cell centered at each latitude."""
    dlat_rad = dlat_deg * DEG2RAD
    dlon_rad = dlon_deg * DEG2RAD
    return (EARTH_RADIUS_KM**2) * dlon_rad * dlat_rad * np.cos(latitude * DEG2RAD)


def skeleton_length_km(mask, sub_lat, sub_lon):
    """Longest shortest-path through the skeleton of a boolean region mask."""
    skeleton = skeletonize(mask)
    coords = np.argwhere(skeleton)
    n_pts = len(coords)
    if n_pts < 2:
        return 0.0

    lat_vals = sub_lat[coords[:, 0]]
    lon_vals = sub_lon[coords[:, 1]]
    idx_map = {(r, c): i for i, (r, c) in enumerate(coords)}

    rows, cols, data = [], [], []
    for i, (r, c) in enumerate(coords):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                j = idx_map.get((r + dr, c + dc))
                if j is not None and j > i:
                    d = haversine_km(lat_vals[i], lon_vals[i], lat_vals[j], lon_vals[j])
                    rows.append(i)
                    cols.append(j)
                    data.append(d)

    if not data:
        return 0.0

    rows_a = np.array(rows)
    cols_a = np.array(cols)
    data_a = np.array(data)
    graph = coo_matrix(
        (np.concatenate([data_a, data_a]), (np.concatenate([rows_a, cols_a]), np.concatenate([cols_a, rows_a]))),
        shape=(n_pts, n_pts),
    )

    n_components, comp_labels = connected_components(graph, directed=False)
    comp_sizes = np.bincount(comp_labels)
    largest_comp = np.argmax(comp_sizes)
    comp_indices = np.where(comp_labels == largest_comp)[0]
    if len(comp_indices) < 2:
        return 0.0
    sub_graph = graph.tocsr()[comp_indices][:, comp_indices]

    dist0 = dijkstra(sub_graph, indices=0, directed=False)
    far_a = int(np.argmax(dist0))
    dist_a = dijkstra(sub_graph, indices=far_a, directed=False)
    return float(np.max(dist_a))


def process_slice(
    ivt_slice,
    ivt_v_slice,
    latitude,
    longitude,
    area_per_lat,
    ivt_threshold,
    strong_threshold,
    min_length_km,
    min_aspect_ratio,
    min_poleward_fraction,
):
    """Return a list of kept-object dicts (with a 'mask_bbox'/'mask' pair to
    paint into the label raster) for one (ensemble_member, lead_time) slice.
    """
    mask = ivt_slice >= ivt_threshold
    labeled, num = ndimage.label(mask, structure=np.ones((3, 3)))
    if num == 0:
        return []

    bboxes = ndimage.find_objects(labeled)
    kept = []
    for obj_label in range(1, num + 1):
        bbox = bboxes[obj_label - 1]
        if bbox is None:
            continue
        sub_labeled = labeled[bbox]
        sub_mask = sub_labeled == obj_label
        lat_range, lon_range = bbox
        sub_lat = latitude[lat_range]
        sub_lon = longitude[lon_range]
        sub_ivt = ivt_slice[bbox]
        sub_ivt_v = ivt_v_slice[bbox]

        length_km = skeleton_length_km(sub_mask, sub_lat, sub_lon)
        if length_km <= 0:
            continue

        area_km2 = float(np.sum(area_per_lat[lat_range][:, None] * sub_mask))
        width_km = area_km2 / length_km
        if width_km <= 0:
            continue
        aspect_ratio = length_km / width_km

        poleward_fraction = float(np.mean(sub_ivt_v[sub_mask] > 0))

        if (
            length_km < min_length_km
            or aspect_ratio < min_aspect_ratio
            or poleward_fraction < min_poleward_fraction
        ):
            continue

        lat2d, lon2d = np.meshgrid(sub_lat, sub_lon, indexing="ij")
        max_ivt = float(np.max(sub_ivt[sub_mask]))
        kept.append(
            {
                "bbox": bbox,
                "mask": sub_mask,
                "length_km": length_km,
                "width_km": width_km,
                "area_km2": area_km2,
                "aspect_ratio": aspect_ratio,
                "poleward_fraction": poleward_fraction,
                "max_ivt": max_ivt,
                "mean_ivt": float(np.mean(sub_ivt[sub_mask])),
                "strong": bool(max_ivt >= strong_threshold),
                "centroid_lat": float(lat2d[sub_mask].mean()),
                "centroid_lon": float(lon2d[sub_mask].mean()),
            }
        )
    return kept


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="IVT NetCDF produced by compute_ivt.py")
    p.add_argument("--ivt-threshold", type=float, default=250.0)
    p.add_argument("--strong-threshold", type=float, default=500.0)
    p.add_argument("--min-length-km", type=float, default=2000.0)
    p.add_argument("--min-aspect-ratio", type=float, default=2.0)
    p.add_argument("--min-poleward-fraction", type=float, default=0.5)
    p.add_argument("--output-raster", default=None)
    p.add_argument("--output-table", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    print(f"Loading {args.input} ...", flush=True)
    ds = xr.open_dataset(args.input)

    latitude = ds["latitude"].values
    longitude = ds["longitude"].values
    members = ds["ensemble_member"].values
    lead_times = ds["lead_time"].values
    valid_times = ds["valid_time"].values
    init_time = ds["init_time"].values

    dlat_deg = float(abs(latitude[1] - latitude[0]))
    dlon_deg = float(abs(longitude[1] - longitude[0]))
    area_per_lat = cell_area_km2(latitude, dlat_deg, dlon_deg)

    n_mem = len(members)
    n_lead = len(lead_times)
    label_raster = np.zeros((n_mem, n_lead, len(latitude), len(longitude)), dtype="int32")

    records = []
    global_id = 0
    n_strong = 0

    print(
        f"Processing {n_mem} member(s) x {n_lead} lead time(s) "
        f"(ivt>={args.ivt_threshold}, length>={args.min_length_km}km, "
        f"aspect>={args.min_aspect_ratio}, poleward_frac>={args.min_poleward_fraction}) ...",
        flush=True,
    )

    for mi, member in enumerate(members):
        ivt_m = ds["ivt"].isel(ensemble_member=mi).values
        ivt_v_m = ds["ivt_v"].isel(ensemble_member=mi).values
        for li in range(n_lead):
            kept = process_slice(
                ivt_m[li],
                ivt_v_m[li],
                latitude,
                longitude,
                area_per_lat,
                args.ivt_threshold,
                args.strong_threshold,
                args.min_length_km,
                args.min_aspect_ratio,
                args.min_poleward_fraction,
            )
            for obj in kept:
                global_id += 1
                lat_range, lon_range = obj["bbox"]
                label_raster[mi, li, lat_range, lon_range][obj["mask"]] = global_id
                if obj["strong"]:
                    n_strong += 1
                records.append(
                    {
                        "object_id": global_id,
                        "ensemble_member": int(member),
                        "lead_time_hours": float(lead_times[li] / np.timedelta64(1, "h")),
                        "valid_time": valid_times[li],
                        "length_km": obj["length_km"],
                        "width_km": obj["width_km"],
                        "area_km2": obj["area_km2"],
                        "aspect_ratio": obj["aspect_ratio"],
                        "max_ivt": obj["max_ivt"],
                        "mean_ivt": obj["mean_ivt"],
                        "poleward_fraction": obj["poleward_fraction"],
                        "strong": obj["strong"],
                        "centroid_lat": obj["centroid_lat"],
                        "centroid_lon": obj["centroid_lon"],
                    }
                )
        print(f"  member {member}: done, running total objects = {global_id}", flush=True)

    df = pd.DataFrame.from_records(records)

    out_ds = xr.Dataset(
        {
            "ar_object_id": (
                ("ensemble_member", "lead_time", "latitude", "longitude"),
                label_raster,
            )
        },
        coords={
            "ensemble_member": members,
            "lead_time": lead_times,
            "latitude": latitude,
            "longitude": longitude,
            "valid_time": ("lead_time", valid_times),
            "init_time": init_time,
        },
    )
    out_ds["ar_object_id"].attrs = {
        "long_name": "Atmospheric river object ID (0 = none)",
        "units": "1",
    }
    out_ds.attrs = {
        "title": "AR objects detected from GEFS IVT (North America)",
        "methodology": (
            f"ivt>={args.ivt_threshold} kg/m/s, 8-connected labeling, "
            f"skeleton-based length>={args.min_length_km} km, "
            f"aspect_ratio>={args.min_aspect_ratio}, "
            f"poleward_fraction>={args.min_poleward_fraction}; "
            f"strong flag at max_ivt>={args.strong_threshold} kg/m/s."
        ),
    }

    base = args.input
    if base.endswith(".nc"):
        base = base[: -len(".nc")]
    output_raster = args.output_raster or f"{base}_ar_objects.nc"
    output_table = args.output_table or f"{base}_ar_objects.csv"

    os.makedirs(os.path.dirname(output_raster) or ".", exist_ok=True)
    out_ds.to_netcdf(output_raster, encoding={"ar_object_id": {"zlib": True, "complevel": 4}})
    df.to_csv(output_table, index=False)

    print(
        f"Done. {global_id} AR object(s) kept ({n_strong} strong) across "
        f"{n_mem * n_lead} slices.",
        flush=True,
    )
    print(f"  raster: {output_raster}", flush=True)
    print(f"  table:  {output_table}", flush=True)
    if not df.empty:
        print(
            f"  length_km range kept: [{df['length_km'].min():.0f}, {df['length_km'].max():.0f}]",
            flush=True,
        )
        print(
            f"  max_ivt range kept: [{df['max_ivt'].min():.0f}, {df['max_ivt'].max():.0f}]",
            flush=True,
        )
    return output_raster, output_table


if __name__ == "__main__":
    main()
