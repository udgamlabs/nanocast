"""Fast parallel WeatherBench 2 ERA5 pre-fetcher -> flat FP16 memmap + Train-only stats + WB2 climatology.

Supports both the 64x32 trial grid (5 levels, ~7.9 GB) and the released 240x121 grid (8 levels, ~168 GB).
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr

from physics import (
    LEVEL_PRESETS,
    SURFACE_PROG_VARS,
    UPPER_VARS,
    WeatherSchema,
    make_schema,
    weatherbench_lat_weights,
)

STORES = {
    "64x32": {
        "era5": "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr",
        "clim": "https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_64x32_equiangular_conservative.zarr",
        "h": 32,
        "w": 64,
        "chunk_t": 100,
    },
    "240x121": {
        "era5": "https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
        "clim": "https://storage.googleapis.com/weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr",
        "h": 121,
        "w": 240,
        "chunk_t": 8,
    },
}


def _to_lat_lon(arr: np.ndarray) -> np.ndarray:
    """WeatherBench 2 stores (..., lon, lat); transpose last two axes to (..., lat, lon)."""
    return np.swapaxes(arr, -2, -1)


def fetch_chunk(ds, schema: WeatherSchema, t0: int, t1: int, level_idx: list[int], h: int, w: int) -> np.ndarray:
    """Fetch a contiguous slice [t0:t1] into float16 array of shape (T, C, H, W)."""
    T = t1 - t0
    n_lv = len(schema.levels)
    buf = np.empty((T, schema.n_total, h, w), dtype=np.float16)
    sl = slice(t0, t1)

    for attempt in range(4):
        try:
            ch = 0
            for v in UPPER_VARS:
                a = ds[v].isel(time=sl, level=level_idx).values
                a = _to_lat_lon(a)
                if v == "specific_humidity":
                    np.maximum(a, 0.0, out=a)
                buf[:, ch:ch + n_lv] = schema.raw_to_storage_np(a, ch, ch + n_lv)
                ch += n_lv

            for v in SURFACE_PROG_VARS:
                a = _to_lat_lon(ds[v].isel(time=sl).values)
                buf[:, ch] = schema.raw_to_storage_np(a, ch, ch + 1)
                ch += 1

            tp = _to_lat_lon(ds["total_precipitation_6hr"].isel(time=sl).values)
            np.maximum(tp, 0.0, out=tp)
            buf[:, ch] = schema.raw_to_storage_np(tp, ch, ch + 1)
            return buf
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def compute_train_stats(mm: np.memmap, schema: WeatherSchema, timestamps_ns: np.ndarray, lats: np.ndarray, train_end: str):
    """Compute area-weighted mean, std, and 6h tendency diff_std strictly on training steps."""
    cutoff = np.datetime64(train_end)
    train_mask = timestamps_ns <= cutoff
    n_train = int(train_mask.sum())
    if n_train < 2:
        n_train = len(timestamps_ns)
        idx = np.arange(n_train)
    else:
        idx = np.where(train_mask)[0]

    step = max(1, (len(idx) - 1) // 6000)
    sample_idx = idx[:-1:step]
    w_lat = weatherbench_lat_weights(lats)[None, None, :, None].astype(np.float64)
    w_sum = float(w_lat.sum()) * mm.shape[-1]

    n_prog = schema.n_prog
    sum_x = np.zeros(n_prog, dtype=np.float64)
    sum_x2 = np.zeros(n_prog, dtype=np.float64)
    sum_d2 = np.zeros(n_prog, dtype=np.float64)
    count = 0

    bs = 128
    for i in range(0, len(sample_idx), bs):
        batch_i = sample_idx[i:i + bs]
        x0 = mm[batch_i, :n_prog].astype(np.float64)
        x1 = mm[batch_i + 1, :n_prog].astype(np.float64)
        sum_x += (x0 * w_lat).sum(axis=(0, 2, 3))
        sum_x2 += (x0 * x0 * w_lat).sum(axis=(0, 2, 3))
        d = x1 - x0
        sum_d2 += (d * d * w_lat).sum(axis=(0, 2, 3))
        count += len(batch_i)

    denom = count * w_sum
    mean = sum_x / denom
    var = np.maximum(sum_x2 / denom - mean * mean, 1e-12)
    std = np.sqrt(var)
    diff_std_raw = np.sqrt(np.maximum(sum_d2 / denom, 1e-14))
    diff_std_norm = np.maximum(diff_std_raw / std, 1e-3)

    return mean.astype(np.float32), std.astype(np.float32), diff_std_norm.astype(np.float32), n_train


def download_climatology(clim_url: str, out_path: str):
    """Download WeatherBench 2 1990-2019 6-hourly climatology for exact ACC evaluation."""
    if os.path.exists(out_path):
        print(f"Climatology already cached at {out_path}", flush=True)
        return
    t0 = time.time()
    ds = xr.open_zarr(clim_url, consolidated=True)
    save = {
        "dayofyear": ds["dayofyear"].values,
        "hour": ds["hour"].values,
        "latitude": ds["latitude"].values,
        "longitude": ds["longitude"].values,
    }
    save["Z500"] = _to_lat_lon(ds["geopotential"].sel(level=500).values).astype(np.float32)
    save["T850"] = _to_lat_lon(ds["temperature"].sel(level=850).values).astype(np.float32)
    save["Q700"] = _to_lat_lon(ds["specific_humidity"].sel(level=700).values).astype(np.float32)
    save["T2M"] = _to_lat_lon(ds["2m_temperature"].values).astype(np.float32)
    save["WSPD10"] = _to_lat_lon(ds["10m_wind_speed"].values).astype(np.float32)
    save["MSLP"] = _to_lat_lon(ds["mean_sea_level_pressure"].values).astype(np.float32)
    np.savez_compressed(out_path, **save)
    print(f"Saved WB2 climatology to {out_path} in {time.time()-t0:.1f}s ({os.path.getsize(out_path)/1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", choices=["64x32", "240x121"], default="64x32")
    ap.add_argument("--levels", type=int, choices=[5, 8], default=5)
    ap.add_argument("--start-year", type=int, default=1979)
    ap.add_argument("--start-date", type=str, default="", help="start at this time instead, e.g. 2022-01-01T00:00 (for a fine-tuning window)")
    ap.add_argument("--end-date", type=str, default="2023-01-10T18:00")
    ap.add_argument("--train-end", type=str, default="2019-12-31T18:00")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-clim", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    schema = make_schema(LEVEL_PRESETS[args.levels])
    cfg = STORES[args.res]
    t0 = time.time()
    print(f"Opening {cfg['era5']} (levels={schema.levels}, n_total={schema.n_total}) ...", flush=True)
    ds = xr.open_zarr(cfg["era5"], consolidated=True)

    all_times = ds["time"].values
    t_start = np.datetime64(args.start_date) if args.start_date else np.datetime64(f"{args.start_year}-01-01T00:00:00")
    t_end = np.datetime64(args.end_date)
    sel_idx = np.where((all_times >= t_start) & (all_times <= t_end))[0]
    i0, i1 = int(sel_idx[0]), int(sel_idx[-1]) + 1
    n_steps = i1 - i0
    times_sel = all_times[i0:i1]
    lats = ds["latitude"].values.astype(np.float64)
    lons = ds["longitude"].values.astype(np.float64)
    h, w = len(lats), len(lons)
    assert (h, w) == (cfg["h"], cfg["w"]), f"Grid mismatch: {(h, w)} vs {(cfg['h'], cfg['w'])}"

    ds_levels = list(ds["level"].values)
    level_idx = [ds_levels.index(lv) for lv in schema.levels]

    print(f"Selected {n_steps} steps ({str(times_sel[0])[:16]} -> {str(times_sel[-1])[:16]}), grid {h}x{w}", flush=True)
    fp16_gb = n_steps * schema.n_total * h * w * 2 / 1e9
    print(f"Target memmap size: {fp16_gb:.2f} GB FP16", flush=True)

    orog = _to_lat_lon(ds["geopotential_at_surface"].values).astype(np.float32)
    orog_norm = (orog - orog.mean()) / (orog.std() + 1e-6)
    lsm = _to_lat_lon(ds["land_sea_mask"].values).astype(np.float32)
    np.savez(
        os.path.join(args.out, "static.npz"),
        orog=orog,
        orog_norm=orog_norm,
        lsm=lsm,
        latitude=lats,
        longitude=lons,
        lat_weights=weatherbench_lat_weights(lats),
    )

    data_path = os.path.join(args.out, "data.fp16")
    mm = np.memmap(data_path, dtype=np.float16, mode="w+", shape=(n_steps, schema.n_total, h, w))

    chunk_t = cfg["chunk_t"]
    block_t = chunk_t if args.res == "64x32" else chunk_t * 4
    tasks = []
    pos = i0
    while pos < i1:
        nxt = min(i1, ((pos // block_t) + 1) * block_t)
        tasks.append((pos, nxt, pos - i0, nxt - i0))
        pos = nxt

    print(f"Fetching {len(tasks)} chunk blocks with {args.workers} threads...", flush=True)
    done_steps = 0

    def _job(spec):
        g0, g1, l0, l1 = spec
        arr = fetch_chunk(ds, schema, g0, g1, level_idx, h, w)
        return l0, l1, arr

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, (l0, l1, arr) in enumerate(ex.map(_job, tasks)):
            mm[l0:l1] = arr
            done_steps += (l1 - l0)
            if (k + 1) % max(1, len(tasks) // 25) == 0 or (k + 1) == len(tasks):
                elapsed = time.time() - t0
                mb_s = (done_steps * schema.n_total * h * w * 2 / 1e6) / max(elapsed, 1e-3)
                eta_min = ((n_steps - done_steps) * schema.n_total * h * w * 2 / 1e6) / max(mb_s, 1e-3) / 60.0
                print(f"  [{k+1}/{len(tasks)}] {done_steps}/{n_steps} steps | {elapsed:.1f}s | {mb_s:.1f} MB/s | ETA {eta_min:.1f}m", flush=True)

    mm.flush()

    print("Computing area-weighted train-only normalization stats...", flush=True)
    mean, std, diff_std_norm, n_train = compute_train_stats(mm, schema, times_sel, lats, args.train_end)
    np.savez(
        os.path.join(args.out, "stats.npz"),
        mean=mean,
        std=std,
        diff_std_norm=diff_std_norm,
        n_train=n_train,
    )

    timestamps_s = (times_sel.astype("datetime64[s]").astype(np.int64))
    np.save(os.path.join(args.out, "timestamps_s.npy"), timestamps_s)
    meta = {
        "res": args.res,
        "h": h,
        "w": w,
        "n_steps": n_steps,
        "n_channels": schema.n_total,
        "n_prog": schema.n_prog,
        "start": str(times_sel[0])[:19],
        "end": str(times_sel[-1])[:19],
        "train_end": args.train_end,
        "n_train": n_train,
        "levels": schema.levels,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if not args.skip_clim:
        download_climatology(cfg["clim"], os.path.join(args.out, "clim.npz"))

    print(f"DONE in {time.time()-t0:.1f}s. Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
