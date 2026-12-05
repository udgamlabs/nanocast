"""Official WeatherBench 2 Held-Out Evaluator (00 UTC & 12 UTC inits, 10-day 40-step rollout).

Supports both the 64x32 trial grid (5 levels, 1-step) and the released 240x121 grid (8 levels, 2-step).
"""
import argparse
import datetime as dt
import json
import math
import os
import time

import numpy as np
import torch

from checkpoint import load_checkpoint, load_stats
from model import build_model
from physics import compute_toa_solar_np, make_schema


def build_clim_lookup(clim_z, timestamps_s: np.ndarray):
    doy_arr = clim_z["dayofyear"]
    hr_arr = clim_z["hour"]
    doy_to_i = {int(d): i for i, d in enumerate(doy_arr)}
    hr_to_i = {int(h): i for i, h in enumerate(hr_arr)}

    di = np.empty(len(timestamps_s), dtype=np.int32)
    hi = np.empty(len(timestamps_s), dtype=np.int32)
    for k, ts in enumerate(timestamps_s):
        d = dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc)
        doy = min(d.timetuple().tm_yday, int(doy_arr.max()))
        di[k] = doy_to_i[doy]
        hi[k] = hr_to_i[d.hour]
    return di, hi


@torch.no_grad()
def evaluate_year(ckpt_path: str, data_dir: str, year: int, batch_size: int = 32, max_inits: int = 0, stats_from: str = ""):
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    ck = load_checkpoint(ckpt_path, map_location=device)
    train_args = ck["args"]
    two_step = bool(train_args.get("two_step", False))
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    schema = make_schema(meta["levels"])
    n_prog = schema.n_prog
    h, w, n_steps = meta["h"], meta["w"], meta["n_steps"]

    static_z = np.load(os.path.join(data_dir, "static.npz"))
    stats_z = load_stats(data_dir, stats_from)
    clim_z = np.load(os.path.join(data_dir, "clim.npz"))
    timestamps_s = np.load(os.path.join(data_dir, "timestamps_s.npy"))

    mm = np.memmap(os.path.join(data_dir, "data.fp16"), dtype=np.float16, mode="r", shape=(n_steps, meta["n_channels"], h, w))
    lats = static_z["latitude"]
    lons = static_z["longitude"]
    solar_arr = compute_toa_solar_np(timestamps_s, lats, lons).astype(np.float16)

    sin_lat = np.broadcast_to(np.sin(np.deg2rad(lats))[:, None], (h, w)).astype(np.float32)
    cos_lat = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], (h, w)).astype(np.float32)
    static_4ch = torch.from_numpy(
        np.stack([static_z["orog_norm"], static_z["lsm"], sin_lat, cos_lat], axis=0)
    ).unsqueeze(0).to(device)

    mean_t = torch.from_numpy(stats_z["mean"]).view(1, n_prog, 1, 1).to(device)
    std_t = torch.from_numpy(stats_z["std"]).view(1, n_prog, 1, 1).to(device)
    diff_std_t = torch.from_numpy(stats_z["diff_std_norm"]).view(1, n_prog, 1, 1).to(device)
    lat_w = static_z["lat_weights"].astype(np.float64)[:, None]

    model = build_model(
        train_args["preset"], h, w, norm_type=train_args["norm"],
        diff_std_norm=diff_std_t, c_prog=n_prog, two_step=two_step,
    ).to(device)
    sd = ck["ema"] if "ema" in ck else ck["model"]
    model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in sd.items()})
    model.eval()

    ts_dt = timestamps_s.astype("datetime64[s]")
    y0 = np.datetime64(f"{year}-01-01T00:00:00")
    y1 = np.datetime64(f"{year}-12-31T18:00:00")
    hours = ((timestamps_s % 86400) // 3600)
    inits = np.where((ts_dt >= y0) & (ts_dt <= y1) & ((hours == 0) | (hours == 12)))[0]
    inits = inits[(inits >= (1 if two_step else 0)) & (inits + 40 < n_steps)]
    if max_inits > 0:
        inits = inits[:max_inits]

    print(f"Evaluating {ckpt_path} on year {year}: {len(inits)} official 00/12z inits (two_step={two_step}, 40 steps)", flush=True)
    clim_di, clim_hi = build_clim_lookup(clim_z, timestamps_s)
    sample_clim = clim_z["Z500"]
    hr_first = (sample_clim.shape[0] == len(clim_z["hour"]))

    def get_clim(var_key, idx_arr):
        d_i = clim_di[idx_arr]
        h_i = clim_hi[idx_arr]
        arr = clim_z[var_key]
        return arr[h_i, d_i] if hr_first else arr[d_i, h_i]

    leads = [4, 12, 20, 28, 40]
    vars_eval = ["Z500", "T850", "T2M", "WSPD10", "MSLP", "Q700"]

    sse = {v: {L: 0.0 for L in leads} for v in vars_eval}
    acc_num = {v: {L: 0.0 for L in leads} for v in vars_eval}
    acc_p2 = {v: {L: 0.0 for L in leads} for v in vars_eval}
    acc_t2 = {v: {L: 0.0 for L in leads} for v in vars_eval}
    nan_count = 0
    t0 = time.time()

    idx = schema.idx
    def extract_fields(arr_prog: np.ndarray) -> dict[str, np.ndarray]:
        u10 = arr_prog[:, idx["10m_u_component_of_wind"]]
        v10 = arr_prog[:, idx["10m_v_component_of_wind"]]
        return {
            "Z500": arr_prog[:, idx["geopotential_500"]],
            "T850": arr_prog[:, idx["temperature_850"]],
            "T2M": arr_prog[:, idx["2m_temperature"]],
            "WSPD10": np.sqrt(u10 * u10 + v10 * v10),
            "MSLP": arr_prog[:, idx["mean_sea_level_pressure"]],
            "Q700": arr_prog[:, idx["specific_humidity_700"]],
        }

    for i in range(0, len(inits), batch_size):
        b_inits = inits[i:i + batch_size]
        b = len(b_inits)
        x0 = torch.from_numpy(np.array(mm[b_inits, :n_prog], copy=True)).to(device=device, dtype=torch.float32)
        cur = (x0 - mean_t) / std_t
        if two_step:
            xp = torch.from_numpy(np.array(mm[b_inits - 1, :n_prog], copy=True)).to(device=device, dtype=torch.float32)
            prev = (xp - mean_t) / std_t
        else:
            prev = None
        st = static_4ch.expand(b, -1, -1, -1)

        for step in range(1, 41):
            s0 = torch.from_numpy(np.array(solar_arr[b_inits + step - 1], copy=True)).to(device=device, dtype=torch.float32).unsqueeze(1)
            s1 = torch.from_numpy(np.array(solar_arr[b_inits + step], copy=True)).to(device=device, dtype=torch.float32).unsqueeze(1)
            forc = torch.cat([st, s0, s1], dim=1)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                nxt, _ = model(cur, forc, prev, use_checkpoint=False)
            prev = cur if two_step else None
            cur = nxt.float()

            if step in leads:
                pred_stored = (cur * std_t + mean_t).cpu().numpy()
                if not np.isfinite(pred_stored).all():
                    nan_count += 1
                pred_np = schema.storage_to_raw_np(pred_stored, n_prog)
                gt_np = schema.storage_to_raw_np(np.array(mm[b_inits + step, :n_prog], copy=True), n_prog)
                pf = extract_fields(pred_np)
                gf = extract_fields(gt_np)
                target_t = b_inits + step
                for v in vars_eval:
                    p_v, g_v = pf[v], gf[v]
                    sse[v][step] += float(((p_v - g_v) ** 2 * lat_w[None]).mean(axis=(1, 2)).sum())
                    c_v = get_clim(v, target_t).astype(np.float64)
                    pa = p_v - c_v
                    ga = g_v - c_v
                    acc_num[v][step] += float((pa * ga * lat_w[None]).mean(axis=(1, 2)).sum())
                    acc_p2[v][step] += float((pa * pa * lat_w[None]).mean(axis=(1, 2)).sum())
                    acc_t2[v][step] += float((ga * ga * lat_w[None]).mean(axis=(1, 2)).sum())

    n = len(inits)
    results = {
        "ckpt": ckpt_path,
        "year": year,
        "res": meta["res"],
        "levels": meta["levels"],
        "two_step": two_step,
        "n_inits": n,
        "nan_batches": nan_count,
        "elapsed_s": round(time.time() - t0, 1),
        "rmse": {},
        "acc": {},
    }
    for v in vars_eval:
        results["rmse"][v] = {f"{L*6}h": round(math.sqrt(sse[v][L] / n), 4) for L in leads}
        results["acc"][v] = {
            f"{L*6}h": round(acc_num[v][L] / max(math.sqrt(acc_p2[v][L] * acc_t2[v][L]), 1e-12), 4)
            for L in leads
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="nanocast_40m.safetensors or a .pt checkpoint from train.py")
    ap.add_argument("--stats-from", default="", help="folder with the released stats.json (use with the released weights)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-inits", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    res = evaluate_year(args.ckpt, args.data_dir, args.year, args.batch_size, args.max_inits, args.stats_from)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
