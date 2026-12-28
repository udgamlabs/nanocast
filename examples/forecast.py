"""NanoCast-40M: a 10-day global forecast with ONNX Runtime.

Downloads the model, config.json, the normalization stats, the static fields and a sample start
(Hurricane Ian, 2022-09-25 00:00 UTC, from ERA5) from Hugging Face, runs 40 six-hour steps and prints
what it sees. Runs on the CPU in about a minute on a laptop.

    pip install -r examples/requirements.txt
    python examples/forecast.py                      # Hurricane Ian, prints the lowest pressure in the Gulf
    python examples/forecast.py --lat 51.5 --lon -0.13 --out forecast.npz

Use your own start: --start FILE --time 2026-12-02T00:00 (raw float16 [2, 44, 121, 240] in the model's stored
units, the state 6 h before the start time and then the state at the start time; see config.json).
"""
import argparse
import datetime as dt
import hashlib
import json
import time

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

REPO = "udgamlabs/NanoCast-40M"

# SHA-256 of each released file, copied from this repository's README ("Files and checksums"). Checked
# after every download (or every read from --local) so a corrupted or tampered file is caught before it
# reaches the model, instead of silently feeding bad weights or a bad start state into the forecast.
HASHES = {
    "nanocast_40m_fp16.onnx": "44368d8b2ea683d1401fd2cc68ad5a183d36741374f87eb77224246702e12df7",
    "nanocast_40m.safetensors": "b62d7159f2fa786cae21dfc5e14836e6df89d9f4c7f45d94f5788db4c9741d34",
    "config.json": "fe7c4f1d804a248d8f930acefde2950a3b309d6f73fc2b0e0f2d4d7e66e6f2ca",
    "stats.json": "95ccda2acc8d2ec90ca631a497503d15f0c297b0e142e8b68c0d68b29bacb8d8",
    "static_240x121.bin": "fe94026abb1a71efc7608295ea8d5ab610936aa1528bc0b1acc78ce52628f9ec",
    "samples/ian_2022-09-25T00Z.bin": "4638b0590732c7229d0aa1aa00ad12f114126e7be40416cab2bbc23006425382",
    "samples/ian_2022-09-25T00Z_era5_truth.bin": "bdef63907a83c909f054d2af1a311b075ea7b2f6c2563aab64f6cd2769ad891c",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def toa_solar(ts, lats, lons):
    """Top-of-atmosphere sunlight, cos(zenith) clipped at 0, for one Unix time (the same formula the model was trained with)."""
    d = (ts - 946728000.0) / 86400.0
    g = np.deg2rad((357.529 + 0.98560028 * d) % 360.0)
    q = (280.459 + 0.98564736 * d) % 360.0
    lam = np.deg2rad(q + 1.915 * np.sin(g) + 0.020 * np.sin(2.0 * g))
    eps = np.deg2rad(23.439 - 0.00000036 * d)
    sin_dec = np.sin(eps) * np.sin(lam)
    cos_dec = np.sqrt(max(0.0, 1.0 - sin_dec * sin_dec))
    hour_angle = ((ts % 86400.0) / 3600.0 - 12.0) * (np.pi / 12.0) + np.deg2rad(lons)[None, :]
    lat = np.deg2rad(lats)[:, None]
    cz = np.sin(lat) * sin_dec + np.cos(lat) * cos_dec * np.cos(hour_angle)
    return (np.maximum(0.0, cz) * (1.0 + 0.0334 * np.cos(g))).astype(np.float32)


def get(name, local):
    path = f"{local}/{name}" if local else hf_hub_download(REPO, name)
    expected = HASHES.get(name)
    if expected is not None:
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"{name}: SHA-256 mismatch (expected {expected}, got {actual}) -- refusing to use a file "
                "that does not match the checksum published in the README"
            )
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", help="start file (default: the Hurricane Ian sample)")
    ap.add_argument("--time", help="start time in UTC, e.g. 2026-12-02T00:00 (needed with --start)")
    ap.add_argument("--steps", type=int, default=40, help="6-hour steps (40 = 10 days)")
    ap.add_argument("--lat", type=float, help="print a 10-day series for the grid point nearest this latitude")
    ap.add_argument("--lon", type=float, help="... and longitude (-180..180 or 0..360)")
    ap.add_argument("--out", help="save the forecast (2 m temperature, 10 m wind, pressure, rain) to this .npz")
    ap.add_argument("--local", help="read the model files from this folder instead of Hugging Face")
    args = ap.parse_args()
    if args.lat is not None and not (-90.0 <= args.lat <= 90.0):
        ap.error(f"--lat must be between -90 and 90 (got {args.lat})")

    cfg = json.load(open(get("config.json", args.local)))
    stats = json.load(open(get(cfg["stats_file"], args.local)))
    H, W, C = cfg["grid"]["height"], cfg["grid"]["width"], cfg["n_prognostic"]
    lats = -90.0 + 1.5 * np.arange(H)
    lons = 1.5 * np.arange(W)
    mean = np.array(stats["mean"], np.float32)[:, None, None]
    std = np.array(stats["std"], np.float32)[:, None, None]
    off = np.array(cfg["storage"]["offset"], np.float32)
    ch = {n: i for i, n in enumerate(cfg["prognostic_channels"])}

    if args.start:
        sample = None
        t0 = dt.datetime.fromisoformat(args.time).replace(tzinfo=dt.timezone.utc).timestamp()
        start = args.start
    else:
        sample = cfg["samples"][0]
        t0 = float(sample["timestamp_s"])
        start = get(sample["file"], args.local)
    state = np.fromfile(start, dtype="<f2").astype(np.float32).reshape(2, C, H, W)
    prev, cur = ((state - mean) / std).astype(np.float16)[:, None]

    static = np.fromfile(get(cfg["static_file"], args.local), dtype="<f4").reshape(2, H, W)
    forc = np.zeros((1, 6, H, W), np.float32)
    forc[0, 0:2] = static
    forc[0, 2] = np.sin(np.deg2rad(lats))[:, None]
    forc[0, 3] = np.cos(np.deg2rad(lats))[:, None]

    sess = ort.InferenceSession(get(cfg["model_file"], args.local), providers=["CPUExecutionProvider"])
    print(f"{cfg['name']}: start {dt.datetime.fromtimestamp(t0, dt.timezone.utc):%Y-%m-%d %H:%M} UTC, {args.steps} steps of 6 h")

    def phys(x_norm, name):
        c = ch[name]
        return x_norm[0, c].astype(np.float32) * std[c] + mean[c]

    keep = {"t2m_c": [], "wind10_ms": [], "mslp_hpa": [], "rain6h_mm": []}
    tic = time.time()
    for s in range(1, args.steps + 1):
        forc[0, 4] = toa_solar(t0 + (s - 1) * 21600, lats, lons)
        forc[0, 5] = toa_solar(t0 + s * 21600, lats, lons)
        nxt, diag = sess.run(None, {"x_prog": cur, "x_prev": prev, "x_forc": forc.astype(np.float16)})
        prev, cur = cur, nxt
        u, v = phys(cur, "10m_u_component_of_wind"), phys(cur, "10m_v_component_of_wind")
        keep["t2m_c"].append(phys(cur, "2m_temperature"))
        keep["wind10_ms"].append(np.hypot(u, v))
        keep["mslp_hpa"].append((phys(cur, "mean_sea_level_pressure") + off[ch["mean_sea_level_pressure"]]) / 100.0)
        keep["rain6h_mm"].append(np.expm1(np.clip(diag[0, 0].astype(np.float32), 0, 8)))
    fc = {k: np.stack(v) for k, v in keep.items()}  # [steps, 121, 240]
    print(f"done in {time.time() - tic:.1f} s, any NaN: {bool(np.isnan(fc['mslp_hpa']).any())}")

    if sample is not None:
        # Lowest sea-level pressure in a box around the Gulf of Mexico and Florida, against ERA5 at the same times.
        box = np.ix_((lats >= 15) & (lats <= 35), (lons >= 360 - 95) & (lons <= 360 - 70))
        truth = np.fromfile(get(sample["truth_file"], args.local), dtype="<f2").astype(np.float32).reshape(5, 4, H, W)
        print("Hurricane Ian, lowest sea-level pressure in the Gulf box (hPa):")
        for k, lead in enumerate([24, 72, 120]):
            if lead // 6 <= args.steps:
                print(f"  +{lead:3d} h  NanoCast {fc['mslp_hpa'][lead // 6 - 1][box].min():7.1f}   ERA5 {truth[k, 2][box].min():7.1f}")

    if args.lat is not None and args.lon is not None:
        y = int(round((args.lat + 90) / 1.5))
        x = int(round((args.lon % 360) / 1.5)) % W
        lon_e = (lons[x] + 180) % 360 - 180
        print(f"Nearest 1.5° grid point: {lats[y]:.1f}, {lon_e:.1f} (a regional forecast, not a street-level one)")
        for s in range(3, args.steps, 4):
            t = dt.datetime.fromtimestamp(t0 + (s + 1) * 21600, dt.timezone.utc)
            print(f"  {t:%a %d %b %H:%M} UTC  {fc['t2m_c'][s][y, x]:5.1f} °C  wind {fc['wind10_ms'][s][y, x]:4.1f} m/s  "
                  f"{fc['mslp_hpa'][s][y, x]:6.1f} hPa  rain {fc['rain6h_mm'][s][y, x]:4.1f} mm/6 h")

    if args.out:
        np.savez_compressed(args.out, lats=lats, lons=lons, start_unix=t0, **fc)
        print("saved", args.out)


if __name__ == "__main__":
    main()
