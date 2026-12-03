"""Physical constants, variable schema (5-level trial & 8-level release), analytic TOA solar insolation, and spherical latitude weights.

Shared by the 64x32 trial grid and the released 240x121 grid, and designed so the
solar insolation formula matches the browser WebGPU JS implementation bit-for-bit.
"""
import math
from dataclasses import dataclass
import numpy as np

LEVEL_PRESETS = {
    5: [1000, 850, 700, 500, 250],
    8: [1000, 925, 850, 700, 500, 300, 200, 100],
}

# Exact geopotential (m^2/s^2) centering offsets per pressure level so values fit cleanly in FP16
Z_OFFSETS_BY_LEVEL = {
    1000: 1000.0,
    925: 7500.0,
    850: 14500.0,
    700: 30000.0,
    600: 42000.0,
    500: 55000.0,
    400: 71000.0,
    300: 90000.0,
    250: 102000.0,
    200: 118000.0,
    150: 136000.0,
    100: 160000.0,
    50: 202000.0,
}

# GraphCast-inspired pressure-level importance weights (focuses capacity on troposphere + surface)
LEVEL_WEIGHTS_BY_LEVEL = {
    1000: 1.0,
    925: 1.0,
    850: 1.05,
    700: 0.95,
    600: 0.95,
    500: 1.10,
    400: 0.85,
    300: 0.75,
    250: 0.65,
    200: 0.55,
    150: 0.45,
    100: 0.35,
    50: 0.25,
}

UPPER_VARS = [
    "geopotential",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "specific_humidity",
]

SURFACE_PROG_VARS = [
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
]

DIAG_VARS = [
    "total_precipitation_6hr",
]

STATIC_VARS = [
    "geopotential_at_surface",
    "land_sea_mask",
]

N_FORC = 6  # orog, lsm, sin_lat, cos_lat, toa_solar(t), toa_solar(t+6h)


@dataclass
class WeatherSchema:
    levels: list[int]
    n_upper: int
    n_surf: int
    n_prog: int
    n_diag: int
    n_total: int
    channel_names: list[str]
    idx: dict[str, int]
    storage_offset: np.ndarray
    storage_scale: np.ndarray

    def raw_to_storage_np(self, raw: np.ndarray, ch_start: int, ch_end: int) -> np.ndarray:
        off = self.storage_offset[ch_start:ch_end]
        sc = self.storage_scale[ch_start:ch_end]
        if raw.ndim == 4:
            off = off[None, :, None, None]
            sc = sc[None, :, None, None]
        elif raw.ndim == 3:
            off = off[0]
            sc = sc[0]
        return ((raw - off) * sc).astype(np.float16)

    def storage_to_raw_np(self, stored: np.ndarray, n_ch: int | None = None) -> np.ndarray:
        if n_ch is None:
            n_ch = self.n_prog
        off = self.storage_offset[:n_ch][None, :, None, None].astype(np.float64)
        sc = self.storage_scale[:n_ch][None, :, None, None].astype(np.float64)
        return stored.astype(np.float64) / sc + off

    def get_channel_loss_weights(self) -> np.ndarray:
        w = np.ones(self.n_prog, dtype=np.float32)
        lvl_w = np.array([LEVEL_WEIGHTS_BY_LEVEL.get(lv, 0.7) for lv in self.levels], dtype=np.float32)
        n_lv = len(self.levels)
        for vi, v in enumerate(UPPER_VARS):
            var_scale = 1.0 if v != "specific_humidity" else 0.7
            w[vi * n_lv:(vi + 1) * n_lv] = var_scale * lvl_w
        # Surface prognostic: T2M, U10, V10, MSLP
        w[self.idx["2m_temperature"]] = 1.25
        w[self.idx["10m_u_component_of_wind"]] = 0.75
        w[self.idx["10m_v_component_of_wind"]] = 0.75
        w[self.idx["mean_sea_level_pressure"]] = 1.05
        w /= w.mean()
        return w


def make_schema(levels: list[int]) -> WeatherSchema:
    levels = [int(lv) for lv in levels]
    n_lv = len(levels)
    n_upper = len(UPPER_VARS) * n_lv
    n_surf = len(SURFACE_PROG_VARS)
    n_prog = n_upper + n_surf
    n_diag = len(DIAG_VARS)
    n_total = n_prog + n_diag
    names = [f"{v}_{lv}" for v in UPPER_VARS for lv in levels] + list(SURFACE_PROG_VARS) + list(DIAG_VARS)
    idx = {name: i for i, name in enumerate(names)}

    offsets = []
    scales = []
    # Z
    for lv in levels:
        offsets.append(Z_OFFSETS_BY_LEVEL[lv])
        scales.append(1.0)
    # T (K -> deg C)
    for _ in levels:
        offsets.append(273.15)
        scales.append(1.0)
    # U, V (m/s)
    for _ in range(2 * n_lv):
        offsets.append(0.0)
        scales.append(1.0)
    # Q (kg/kg -> g/kg)
    for _ in levels:
        offsets.append(0.0)
        scales.append(1000.0)
    # Surface: T2M, U10, V10, MSLP
    offsets.extend([273.15, 0.0, 0.0, 101325.0])
    scales.extend([1.0, 1.0, 1.0, 1.0])
    # Diagnostic: TP6h (m -> mm)
    offsets.append(0.0)
    scales.append(1000.0)

    return WeatherSchema(
        levels=levels,
        n_upper=n_upper,
        n_surf=n_surf,
        n_prog=n_prog,
        n_diag=n_diag,
        n_total=n_total,
        channel_names=names,
        idx=idx,
        storage_offset=np.array(offsets, dtype=np.float32),
        storage_scale=np.array(scales, dtype=np.float32),
    )


# Backward-compatible 5-level module defaults
DEFAULT_SCHEMA = make_schema(LEVEL_PRESETS[5])
LEVELS = DEFAULT_SCHEMA.levels
N_UPPER = DEFAULT_SCHEMA.n_upper
N_SURF = DEFAULT_SCHEMA.n_surf
N_PROG = DEFAULT_SCHEMA.n_prog
N_DIAG = DEFAULT_SCHEMA.n_diag
N_TOTAL = DEFAULT_SCHEMA.n_total
CHANNEL_NAMES = DEFAULT_SCHEMA.channel_names
IDX = DEFAULT_SCHEMA.idx
STORAGE_OFFSET = DEFAULT_SCHEMA.storage_offset
STORAGE_SCALE = DEFAULT_SCHEMA.storage_scale
raw_to_storage_np = DEFAULT_SCHEMA.raw_to_storage_np
storage_to_raw_np = DEFAULT_SCHEMA.storage_to_raw_np
get_channel_loss_weights = DEFAULT_SCHEMA.get_channel_loss_weights


def weatherbench_lat_weights(lats_deg: np.ndarray) -> np.ndarray:
    """WeatherBench 2 latitude area weights (exact spherical-band integration, mean 1.0)."""
    lats = np.asarray(lats_deg, dtype=np.float64)
    if len(lats) < 2:
        return np.ones_like(lats, dtype=np.float32)
    edges = np.empty(len(lats) + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (lats[:-1] + lats[1:])
    edges[0] = np.clip(lats[0] - 0.5 * (lats[1] - lats[0]), -90.0, 90.0)
    edges[-1] = np.clip(lats[-1] + 0.5 * (lats[-1] - lats[-2]), -90.0, 90.0)
    w = np.abs(np.sin(np.deg2rad(edges[1:])) - np.sin(np.deg2rad(edges[:-1])))
    w = w / np.mean(w)
    return w.astype(np.float32)


def compute_toa_solar_np(timestamps_s: np.ndarray, lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Analytic normalized TOA incoming solar insolation cos(zenith)+ in [0, ~1.03]."""
    ts = np.atleast_1d(np.asarray(timestamps_s, dtype=np.float64))
    days_j2000 = (ts - 946728000.0) / 86400.0
    g = np.deg2rad((357.529 + 0.98560028 * days_j2000) % 360.0)
    q = (280.459 + 0.98564736 * days_j2000) % 360.0
    lam = np.deg2rad(q + 1.915 * np.sin(g) + 0.020 * np.sin(2.0 * g))
    eps = np.deg2rad(23.439 - 0.00000036 * days_j2000)
    sin_dec = np.sin(eps) * np.sin(lam)
    cos_dec = np.sqrt(np.maximum(0.0, 1.0 - sin_dec * sin_dec))
    inv_r2 = 1.0 + 0.0334 * np.cos(g)

    utc_hour = (ts % 86400.0) / 3600.0
    lon_rad = np.deg2rad(lons_deg)[None, None, :]
    lat_rad = np.deg2rad(lats_deg)[None, :, None]
    hour_angle = (utc_hour[:, None, None] - 12.0) * (math.pi / 12.0) + lon_rad

    cos_z = (
        np.sin(lat_rad) * sin_dec[:, None, None]
        + np.cos(lat_rad) * cos_dec[:, None, None] * np.cos(hour_angle)
    )
    insol = np.maximum(0.0, cos_z) * inv_r2[:, None, None]
    return insol.astype(np.float32)


def tp_storage_to_model(tp_mm: "torch.Tensor") -> "torch.Tensor":
    """Convert stored 6h precipitation (already in mm) to log1p(mm) target space."""
    import torch  # only the training code needs torch; gfs_snapshot.py does not
    return torch.log1p(torch.clamp(tp_mm, min=0.0))


def model_to_tp_mm(y: "torch.Tensor") -> "torch.Tensor":
    """Convert model log1p(mm) output back to mm."""
    import torch
    return torch.expm1(torch.clamp(y, min=0.0, max=8.0))
