"""Live NOAA GFS 0.5-deg -> NanoCast 240x121 (1.5-deg) 8-level 2-step FP16 binary snapshot.

Fetches ONLY the 44 required GRIB2 byte ranges via public AWS S3 `.idx` files (~10 MB per cycle,
no credentials needed), decodes in memory with eccodes, aligns grid-for-grid with WeatherBench 2
ERA5 240x121 (lat -90..+90, lon 0..358.5), and writes browser-ready FP16 binary + JSON metadata.
"""
import argparse
import datetime as dt
import gzip
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import eccodes
import numpy as np

from physics import LEVEL_PRESETS, UPPER_VARS, SURFACE_PROG_VARS, make_schema

GFS_BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GRAVITY = 9.80665

# Map NanoCast variable names -> NOAA GFS GRIB2 `.idx` field tokens
UPPER_GFS_MAP = {
    "geopotential": ("HGT", GRAVITY),
    "temperature": ("TMP", 1.0),
    "u_component_of_wind": ("UGRD", 1.0),
    "v_component_of_wind": ("VGRD", 1.0),
    "specific_humidity": ("SPFH", 1.0),
}

SURF_GFS_MAP = {
    "2m_temperature": ("TMP", "2 m above ground", 1.0),
    "10m_u_component_of_wind": ("UGRD", "10 m above ground", 1.0),
    "10m_v_component_of_wind": ("VGRD", "10 m above ground", 1.0),
    "mean_sea_level_pressure": ("PRMSL", "mean sea level", 1.0),
}


def http_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 30) -> bytes:
    headers = {"User-Agent": "NanoCast/1.0 (+https://udgamlabs.com/models/nanocast)"}
    if byte_range is not None:
        b0, b1 = byte_range
        headers["Range"] = f"bytes={b0}-{b1}" if b1 is not None else f"bytes={b0}-"
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))


def find_latest_cycle(now_utc: dt.datetime | None = None) -> dt.datetime:
    """Find the most recent 6-hourly GFS 0p50 cycle with a live `.idx` file on S3."""
    if now_utc is None:
        now_utc = dt.datetime.now(dt.timezone.utc)
    # Round down to nearest 6h
    hr = (now_utc.hour // 6) * 6
    cand = now_utc.replace(hour=hr, minute=0, second=0, microsecond=0)
    for step_back in range(8):
        c = cand - dt.timedelta(hours=6 * step_back)
        url = f"{GFS_BASE}/gfs.{c:%Y%m%d}/{c:%H}/atmos/gfs.t{c:%H}z.pgrb2.0p50.f000.idx"
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=10) as r:
                if r.status == 200:
                    return c
        except Exception:
            continue
    raise RuntimeError("Could not find a live NOAA GFS 0p50 cycle in the last 48h")


def parse_idx(idx_text: str) -> list[dict]:
    lines = [ln.strip() for ln in idx_text.splitlines() if ln.strip()]
    entries = []
    for ln in lines:
        parts = ln.split(":")
        if len(parts) < 6:
            continue
        entries.append({
            "num": int(parts[0]),
            "offset": int(parts[1]),
            "var": parts[3],
            "level": parts[4],
            "end": None,
        })
    for i in range(len(entries) - 1):
        entries[i]["end"] = entries[i + 1]["offset"] - 1
    return entries


def decode_grib_240x121(raw_bytes: bytes) -> np.ndarray:
    """Decode one GFS 0.5-deg GRIB2 message (361x720, +90..-90) -> ERA5 1.5-deg (121x240, -90..+90)."""
    gid = eccodes.codes_new_from_message(raw_bytes)
    try:
        ni = eccodes.codes_get_long(gid, "Ni")
        nj = eccodes.codes_get_long(gid, "Nj")
        vals = eccodes.codes_get_values(gid).reshape(nj, ni)
    finally:
        eccodes.codes_release(gid)
    assert (nj, ni) == (361, 720), f"Unexpected GFS grid {(nj, ni)}"
    # GFS lat is +90 -> -90 (descending); flip to -90 -> +90, then exact ::3 subsample to 121x240
    vals_sn = vals[::-1, :]
    grid = vals_sn[::3, ::3].astype(np.float32)
    assert grid.shape == (121, 240)
    return grid


def fetch_gfs_cycle(cycle: dt.datetime, levels: list[int], workers: int = 12) -> tuple[np.ndarray, int]:
    """Fetch and assemble one cycle into FP16 storage-space tensor of shape (N_PROG, 121, 240)."""
    schema = make_schema(levels)
    grib_url = f"{GFS_BASE}/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p50.f000"
    idx_url = grib_url + ".idx"
    idx_entries = parse_idx(http_get(idx_url).decode("utf-8"))
    lookup = {(e["var"], e["level"]): (e["offset"], e["end"]) for e in idx_entries}

    jobs = []
    ch = 0
    for v in UPPER_VARS:
        gfs_var, mult = UPPER_GFS_MAP[v]
        for lv in levels:
            key = (gfs_var, f"{lv} mb")
            if key not in lookup:
                raise KeyError(f"Missing GFS field {key} in {idx_url}")
            jobs.append((ch, v, lookup[key], mult))
            ch += 1
    for v in SURFACE_PROG_VARS:
        gfs_var, gfs_lv, mult = SURF_GFS_MAP[v]
        key = (gfs_var, gfs_lv)
        if key not in lookup:
            raise KeyError(f"Missing GFS field {key} in {idx_url}")
        jobs.append((ch, v, lookup[key], mult))
        ch += 1

    out = np.empty((schema.n_prog, 121, 240), dtype=np.float16)
    total_bytes = 0

    def _run(job):
        ch_i, vname, rng, mult = job
        b = http_get(grib_url, byte_range=rng)
        arr = decode_grib_240x121(b) * mult
        if vname == "specific_humidity":
            np.maximum(arr, 0.0, out=arr)
        # Convert single channel to storage FP16
        stored = ((arr - schema.storage_offset[ch_i]) * schema.storage_scale[ch_i]).astype(np.float16)
        return ch_i, stored, len(b)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ch_i, stored, nb in ex.map(_run, jobs):
            out[ch_i] = stored
            total_bytes += nb

    assert np.isfinite(out).all(), f"NaN/Inf detected in GFS cycle {cycle}"
    return out, total_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, choices=[5, 8], default=8)
    ap.add_argument("--cycle", type=str, default="", help="Optional UTC YYYYMMDDHH (default: latest live)")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    levels = LEVEL_PRESETS[args.levels]
    schema = make_schema(levels)

    if args.cycle:
        cur_cycle = dt.datetime.strptime(args.cycle, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)
    else:
        cur_cycle = find_latest_cycle()
    prev_cycle = cur_cycle - dt.timedelta(hours=6)

    print(f"Fetching live NOAA GFS 0p50: prev={prev_cycle:%Y-%m-%d %HZ}, cur={cur_cycle:%Y-%m-%d %HZ} ({schema.n_prog} ch)...", flush=True)
    prev_arr, b_prev = fetch_gfs_cycle(prev_cycle, levels, workers=args.workers)
    cur_arr, b_cur = fetch_gfs_cycle(cur_cycle, levels, workers=args.workers)

    # Sanity checks in SI / intuitive units
    t2m_c = cur_arr[schema.idx["2m_temperature"]].astype(np.float32)
    mslp_hpa = (cur_arr[schema.idx["mean_sea_level_pressure"]].astype(np.float32) + 101325.0) / 100.0
    u10 = cur_arr[schema.idx["10m_u_component_of_wind"]].astype(np.float32)
    v10 = cur_arr[schema.idx["10m_v_component_of_wind"]].astype(np.float32)
    wspd = np.sqrt(u10 * u10 + v10 * v10)
    z500_dam = (cur_arr[schema.idx["geopotential_500"]].astype(np.float32) + 55000.0) / (GRAVITY * 10.0)

    os.makedirs(args.out_dir, exist_ok=True)
    stacked = np.stack([prev_arr, cur_arr], axis=0)  # (2, N_PROG, 121, 240) float16 little-endian
    raw_bytes = stacked.astype("<f2").tobytes()

    bin_path = os.path.join(args.out_dir, "gfs_latest.bin")
    gz_path = os.path.join(args.out_dir, "gfs_latest.bin.gz")
    with open(bin_path, "wb") as f:
        f.write(raw_bytes)
    with gzip.open(gz_path, "wb", compresslevel=6) as f:
        f.write(raw_bytes)

    meta = {
        "id": "live_gfs",
        "title": f"Live Global Weather ({cur_cycle:%Y-%m-%d %H:00} UTC)",
        "source": "NOAA GFS 0.5° Analysis (public AWS S3)",
        "cycle_utc": cur_cycle.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prev_cycle_utc": prev_cycle.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timestamp_s": int(cur_cycle.timestamp()),
        "h": 121,
        "w": 240,
        "levels": levels,
        "n_prog": schema.n_prog,
        "two_step": True,
        "dtype": "float16",
        "raw_bytes": len(raw_bytes),
        "gz_bytes": os.path.getsize(gz_path),
        "summary": {
            "t2m_min_c": round(float(t2m_c.min()), 1),
            "t2m_max_c": round(float(t2m_c.max()), 1),
            "mslp_min_hpa": round(float(mslp_hpa.min()), 1),
            "mslp_max_hpa": round(float(mslp_hpa.max()), 1),
            "wspd10_max_ms": round(float(wspd.max()), 1),
            "z500_min_dam": round(float(z500_dam.min()), 1),
            "z500_max_dam": round(float(z500_dam.max()), 1),
        },
    }
    meta_path = os.path.join(args.out_dir, "gfs_latest.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"DONE in {time.time()-t0:.1f}s | downloaded {(b_prev+b_cur)/1e6:.2f} MB GRIB ranges -> "
        f"{len(raw_bytes)/1e6:.2f} MB raw ({os.path.getsize(gz_path)/1e6:.2f} MB gz)\n"
        f"Sanity: T2M=[{meta['summary']['t2m_min_c']}, {meta['summary']['t2m_max_c']}] °C | "
        f"MSLP=[{meta['summary']['mslp_min_hpa']}, {meta['summary']['mslp_max_hpa']}] hPa | "
        f"WSPD10 max={meta['summary']['wspd10_max_ms']} m/s | Z500=[{meta['summary']['z500_min_dam']}, {meta['summary']['z500_max_dam']}] dam",
        flush=True,
    )


if __name__ == "__main__":
    main()
