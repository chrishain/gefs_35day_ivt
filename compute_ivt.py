#!/usr/bin/env python
"""Compute Integrated Vapor Transport (IVT) from the dynamical.org NOAA GEFS
35-day, 0.5deg forecast, for every ensemble member, every 6 hours, over a
North America domain, and write the result to NetCDF.

Data source: https://dynamical.org/catalog/noaa-gefs-forecast-35-day-0-5-degree-virtual/
License: CC BY 4.0. Attribution: "NOAA NWS NCEP GEFS data processed by
dynamical.org from NOAA Open Data Dissemination archives."

IVT methodology: IVT_x = (1/g) * integral(q * wind_x dp) from the surface up
to --top-hpa, IVT = sqrt(IVT_u**2 + IVT_v**2), units kg m-1 s-1. Pressure
levels below the local surface are handled by clipping each level's pressure
to min(level_pressure, surface_pressure) before integrating with the
trapezoidal rule, so sub-surface levels contribute a zero-width segment while
the lowest still-valid level is implicitly held constant down to the real
surface.

Each ensemble member is fetched and reduced independently (and in parallel,
up to --concurrency members at once) so peak memory stays bounded to a few
members' worth of raw (humidity, wind) data rather than the whole ensemble.
Opening the dataset with dask chunks spanning its *full* extent (every
init_time/member/lead_time/level in the whole 2020-present archive) is
avoided on purpose -- it forces xarray to materialize a task graph with
hundreds of millions of virtual chunks before any subsetting happens, which
is itself extremely slow/memory-hungry. Plain lazy zarr indexing (chunks=None)
lets .sel()/.isel() fetch only the chunks actually needed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import icechunk
import numpy as np
import xarray as xr

G = 9.80665  # m/s^2

BUCKET = "dynamical-noaa-gefs"
PREFIX = "noaa-gefs-forecast-35-day-0-5-degree-virtual/v0.1.0.icechunk"
REGION = "us-west-2"

ATTRIBUTION = (
    "NOAA NWS NCEP GEFS data processed by dynamical.org from NOAA Open Data "
    "Dissemination archives. Dataset: "
    "https://dynamical.org/catalog/noaa-gefs-forecast-35-day-0-5-degree-virtual/ "
    "(CC BY 4.0)."
)


def open_store():
    storage = icechunk.s3_storage(
        bucket=BUCKET, prefix=PREFIX, region=REGION, anonymous=True
    )
    authorize = icechunk.containers_credentials(
        {"s3://noaa-gefs-pds/": icechunk.s3_anonymous_credentials()}
    )
    repo = icechunk.Repository.open(storage, authorize_virtual_chunk_access=authorize)
    return repo


def parse_members(spec: str, all_members: np.ndarray) -> np.ndarray:
    if spec == "all":
        return all_members
    return np.array([int(x) for x in spec.split(",")], dtype=all_members.dtype)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-time", default="latest", help="YYYY-MM-DD(THH) or 'latest'")
    p.add_argument("--members", default="all", help="'all' or comma list e.g. 0,1,2")
    p.add_argument("--max-lead-hours", type=float, default=840.0)
    p.add_argument("--top-hpa", type=float, default=300.0)
    p.add_argument("--lat-min", type=float, default=5.0)
    p.add_argument("--lat-max", type=float, default=75.0)
    p.add_argument("--lon-min", type=float, default=-170.0)
    p.add_argument("--lon-max", type=float, default=-50.0)
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--concurrency", type=int, default=4, help="members processed in parallel")
    return p


def compute_member_ivt(repo, init_time, member, lead_sel, plevel_sel, lat_slice, lon_slice):
    """Fetch this member's q/u/v/psfc for the requested subset and reduce to IVT.

    Returns (ivt_u, ivt_v, ivt) each shaped (lead_time, latitude, longitude), float32.
    """
    session = repo.readonly_session("main")
    store = session.store
    ds_root = xr.open_zarr(store, chunks=None, consolidated=False)
    ds_p = xr.open_zarr(store, group="pressure_level", chunks=None, consolidated=False)

    sel_common = dict(
        init_time=init_time,
        ensemble_member=member,
        lead_time=lead_sel,
        latitude=lat_slice,
        longitude=lon_slice,
    )

    # downcast to float32 immediately after loading to roughly halve peak memory
    q = ds_p["specific_humidity"].sel(**sel_common, pressure_level=plevel_sel).load().astype("float32")
    u = ds_p["wind_u"].sel(**sel_common, pressure_level=plevel_sel).load().astype("float32")
    v = ds_p["wind_v"].sel(**sel_common, pressure_level=plevel_sel).load().astype("float32")
    psfc = ds_root["pressure_surface"].sel(**sel_common).load().astype("float32")

    # q, u, v dims: (lead_time, latitude, longitude, pressure_level)
    # psfc dims: (lead_time, latitude, longitude)
    p_pa = (plevel_sel.astype("float32") * 100.0)  # hPa -> Pa, shape (level,)
    p_eff = np.minimum(p_pa[None, None, None, :], psfc.values[..., None])

    qu = (q * u).values
    qv = (q * v).values

    integral_u = np.trapezoid(qu, x=p_eff, axis=-1)
    integral_v = np.trapezoid(qv, x=p_eff, axis=-1)

    ivt_u = (integral_u / G).astype("float32")
    ivt_v = (integral_v / G).astype("float32")
    ivt = np.sqrt(ivt_u**2 + ivt_v**2).astype("float32")
    return ivt_u, ivt_v, ivt


def main(argv=None):
    args = build_parser().parse_args(argv)

    print("Opening icechunk repository (metadata only)...", flush=True)
    repo = open_store()
    session = repo.readonly_session("main")
    ds_root = xr.open_zarr(session.store, chunks=None, consolidated=False)
    ds_p = xr.open_zarr(session.store, group="pressure_level", chunks=None, consolidated=False)

    # --- resolve init_time ---
    if args.init_time == "latest":
        init_time = ds_root["init_time"].values[-1]
    else:
        init_time = np.datetime64(args.init_time)
    print(f"init_time = {init_time}", flush=True)

    # --- ensemble members ---
    members = parse_members(args.members, ds_root["ensemble_member"].values)
    print(f"ensemble_member = {members}", flush=True)

    # --- lead_time: every 6h, capped ---
    lead_vals_all = ds_root["lead_time"].values
    lead_hours_all = lead_vals_all / np.timedelta64(1, "h")
    mask = (lead_hours_all % 6 == 0) & (lead_hours_all <= args.max_lead_hours)
    lead_sel = lead_vals_all[mask]
    print(
        f"lead_time steps = {len(lead_sel)} "
        f"(0 to {lead_hours_all[mask].max():.0f}h, every 6h)",
        flush=True,
    )

    # --- pressure levels ---
    plevels_all = ds_p["pressure_level"].values
    plevel_sel = np.sort(plevels_all[(plevels_all <= 1000.0) & (plevels_all >= args.top_hpa)])
    print(f"pressure levels ({len(plevel_sel)}) = {plevel_sel} hPa", flush=True)

    # --- spatial box ---
    lat_slice = slice(args.lat_max, args.lat_min)  # latitude is descending in dataset
    lon_slice = slice(args.lon_min, args.lon_max)

    # resolve lat/lon/valid_time once up front (cheap metadata-only reads)
    latitude = ds_root["latitude"].sel(latitude=lat_slice).values
    longitude = ds_root["longitude"].sel(longitude=lon_slice).values
    valid_time = ds_root["valid_time"].sel(init_time=init_time, lead_time=lead_sel).values
    print(f"grid = {len(latitude)} x {len(longitude)} (lat x lon)", flush=True)

    n_lead = len(lead_sel)
    n_lat = len(latitude)
    n_lon = len(longitude)
    n_mem = len(members)

    ivt_u_all = np.empty((n_mem, n_lead, n_lat, n_lon), dtype="float32")
    ivt_v_all = np.empty((n_mem, n_lead, n_lat, n_lon), dtype="float32")
    ivt_all = np.empty((n_mem, n_lead, n_lat, n_lon), dtype="float32")

    print(
        f"Fetching {n_mem} member(s) x {n_lead} lead time(s) x {len(plevel_sel)} level(s) "
        f"x 3 variables (+ pressure_surface), concurrency={args.concurrency} ...",
        flush=True,
    )

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {
            ex.submit(
                compute_member_ivt,
                repo,
                init_time,
                m,
                lead_sel,
                plevel_sel,
                lat_slice,
                lon_slice,
            ): idx
            for idx, m in enumerate(members)
        }
        for fut in as_completed(futures):
            idx = futures[fut]
            ivt_u_all[idx], ivt_v_all[idx], ivt_all[idx] = fut.result()
            done += 1
            elapsed = time.time() - t0
            print(
                f"  member {members[idx]} done ({done}/{n_mem}), "
                f"elapsed={elapsed:.1f}s, ivt range=[{ivt_all[idx].min():.1f}, "
                f"{ivt_all[idx].max():.1f}] kg/m/s",
                flush=True,
            )

    out = xr.Dataset(
        {
            "ivt_u": (("ensemble_member", "lead_time", "latitude", "longitude"), ivt_u_all),
            "ivt_v": (("ensemble_member", "lead_time", "latitude", "longitude"), ivt_v_all),
            "ivt": (("ensemble_member", "lead_time", "latitude", "longitude"), ivt_all),
        },
        coords={
            "ensemble_member": members,
            "lead_time": lead_sel,
            "latitude": latitude,
            "longitude": longitude,
            "valid_time": ("lead_time", valid_time),
            "init_time": init_time,
        },
    )

    out["ivt_u"].attrs = {
        "long_name": "Zonal integrated vapor transport",
        "units": "kg m-1 s-1",
    }
    out["ivt_v"].attrs = {
        "long_name": "Meridional integrated vapor transport",
        "units": "kg m-1 s-1",
    }
    out["ivt"].attrs = {
        "long_name": "Integrated vapor transport magnitude",
        "units": "kg m-1 s-1",
    }
    out.attrs = {
        "title": "IVT computed from NOAA GEFS 35-day 0.5deg forecast (North America)",
        "source_attribution": ATTRIBUTION,
        "methodology": (
            f"IVT_x = (1/g) * trapz(specific_humidity * wind_x, p) from the surface "
            f"up to {args.top_hpa:.0f} hPa; sub-surface pressure levels clipped to "
            f"min(level_pressure, pressure_surface) before integrating. g={G} m/s^2."
        ),
        "created": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    if args.output is None:
        init_str = np.datetime_as_string(init_time, unit="h").replace(":", "")
        output_path = f"output/gefs_ivt_na_{init_str}Z.nc"
    else:
        output_path = args.output

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    encoding = {var: {"zlib": True, "complevel": 4} for var in ["ivt_u", "ivt_v", "ivt"]}

    print(f"Writing to {output_path} ...", flush=True)
    out.to_netcdf(output_path, encoding=encoding)

    elapsed = time.time() - t0
    print(f"Done: {output_path} (total {elapsed:.1f}s)", flush=True)
    return output_path


if __name__ == "__main__":
    main()
