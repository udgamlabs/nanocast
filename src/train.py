"""NanoCast trainer: stage 1 (one 6-hour step at a time), then a rollout curriculum (the model feeds on its own forecasts
for K steps: 2, 4, 8, 12, 16, 20).

This is the script NanoCast-40M was trained with. It also fine-tunes the released weights: pass --init-from
nanocast_40m.safetensors and --stats-from the folder with the released stats.json, so the inputs are normalised exactly
as in pretraining. See "Fine-tuning" in the README for the commands.

Data: a folder made by data_prep.py (data.fp16, meta.json, static.npz, stats.npz, timestamps_s.npy).
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from checkpoint import load_checkpoint, load_stats
from model import build_model
from physics import (
    WeatherSchema,
    compute_toa_solar_np,
    make_schema,
    tp_storage_to_model,
)


class ERA5RolloutDataset(Dataset):
    def __init__(
        self,
        data_source,
        data_shape: tuple,
        solar_arr: np.ndarray,
        valid_indices: np.ndarray,
        rollout_k: int = 1,
        two_step: bool = False,
    ):
        # data_source is either an in-RAM ndarray or a file path string (opened lazily per worker)
        self.data_source = data_source
        self.data_shape = data_shape
        self._mm = None if isinstance(data_source, str) else data_source
        self.solar = solar_arr
        self.indices = valid_indices
        self.rollout_k = rollout_k
        self.two_step = two_step

    def _get_data(self):
        if self._mm is None:
            self._mm = np.memmap(self.data_source, dtype=np.float16, mode="r", shape=self.data_shape)
        return self._mm

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        arr = self._get_data()
        t = int(self.indices[i])
        k = self.rollout_k
        if self.two_step:
            seq = np.array(arr[t - 1:t + k + 1], copy=True)  # (K+2, C, H, W)
        else:
            seq = np.array(arr[t:t + k + 1], copy=True)      # (K+1, C, H, W)
        sol = np.array(self.solar[t:t + k + 1], copy=True)   # (K+1, H, W)
        return torch.from_numpy(seq), torch.from_numpy(sol)


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_to(self, model: nn.Module):
        target_sd = model.state_dict()
        loaded = {k: v.to(dtype=target_sd[k].dtype, device=target_sd[k].device) for k, v in self.shadow.items()}
        model.load_state_dict(loaded)


@torch.no_grad()
def quick_val_rollout(
    model: nn.Module,
    schema: WeatherSchema,
    data_arr,
    solar_arr,
    static_4ch: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    lat_w: torch.Tensor,
    val_inits: np.ndarray,
    device: torch.device,
    amp_dtype,
    two_step: bool = False,
    max_steps: int = 40,
):
    """Fast multi-day validation on evenly sampled 2021 initializations."""
    model.eval()
    eval_leads = [L for L in (4, 12, 20, 28, 40) if L <= max_steps]
    n_prog = schema.n_prog
    z500_i = schema.idx["geopotential_500"]
    t850_i = schema.idx["temperature_850"]
    t2m_i = schema.idx["2m_temperature"]
    mslp_i = schema.idx["mean_sea_level_pressure"]

    sse = {name: {L: 0.0 for L in eval_leads} for name in ("Z500", "T850", "T2M", "MSLP")}
    count = 0
    bs = 16
    w_map = lat_w.view(1, 1, -1, 1)

    for i in range(0, len(val_inits), bs):
        inits = val_inits[i:i + bs]
        b = len(inits)
        x0 = torch.from_numpy(np.array(data_arr[inits, :n_prog], copy=True)).to(device=device, dtype=torch.float32)
        cur = (x0 - mean_t) / std_t
        if two_step:
            xp = torch.from_numpy(np.array(data_arr[inits - 1, :n_prog], copy=True)).to(device=device, dtype=torch.float32)
            prev = (xp - mean_t) / std_t
        else:
            prev = None
        st = static_4ch.expand(b, -1, -1, -1)

        for step in range(1, max_steps + 1):
            s0 = torch.from_numpy(np.array(solar_arr[inits + step - 1], copy=True)).to(device=device, dtype=torch.float32).unsqueeze(1)
            s1 = torch.from_numpy(np.array(solar_arr[inits + step], copy=True)).to(device=device, dtype=torch.float32).unsqueeze(1)
            forc = torch.cat([st, s0, s1], dim=1)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                nxt, _ = model(cur, forc, prev, use_checkpoint=False)
            prev = cur if two_step else None
            cur = nxt.float()

            if step in sse["Z500"]:
                gt = torch.from_numpy(np.array(data_arr[inits + step, :n_prog], copy=True)).to(device=device, dtype=torch.float32)
                pred_phys = cur * std_t + mean_t
                err2 = (pred_phys - gt).pow(2) * w_map
                sse["Z500"][step] += float(err2[:, z500_i].mean(dim=(1, 2)).sum())
                sse["T850"][step] += float(err2[:, t850_i].mean(dim=(1, 2)).sum())
                sse["T2M"][step] += float(err2[:, t2m_i].mean(dim=(1, 2)).sum())
                sse["MSLP"][step] += float(err2[:, mslp_i].mean(dim=(1, 2)).sum())
        count += b

    out = {}
    for name in sse:
        out[name] = {f"{L*6}h": round(math.sqrt(sse[name][L] / max(count, 1)), 3) for L in eval_leads}
    model.train()
    return out


def build_split_indices(timestamps_s: np.ndarray, train_end: str, val_year: int, max_k: int, two_step: bool = False):
    ts = timestamps_s.astype("datetime64[s]")
    train_cut = np.datetime64(train_end)
    val_start = np.datetime64(f"{val_year}-01-01T00:00:00")
    val_end = np.datetime64(f"{val_year}-12-31T18:00:00")

    n = len(ts)
    min_i = 1 if two_step else 0
    train_idx = np.where(ts <= train_cut)[0]
    train_idx = train_idx[train_idx >= min_i]
    if len(train_idx) > max_k:
        train_idx = train_idx[:-max_k]
    else:
        train_idx = np.arange(min_i, max(min_i + 1, n - max_k))

    val_idx = np.where((ts >= val_start) & (ts <= val_end))[0]
    val_idx = val_idx[val_idx >= min_i]
    if len(val_idx) > 40:
        val_inits = val_idx[:-40:20]
    else:
        val_inits = train_idx[:min(4, len(train_idx))]
    return train_idx, val_inits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--preset", type=str, default="g2_40m_v2", help="g2_40m_v2 is NanoCast-40M")
    ap.add_argument("--norm", choices=["ln", "bn"], default="bn")
    ap.add_argument("--two-step", action="store_true", help="Condition on [x_t, x_t - x_{t-1}]")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--stage1-steps", type=int, default=25000)
    ap.add_argument("--curriculum", type=str, default="2:2500:1e-4,4:2500:6e-5,8:2500:3e-5,12:2000:1.5e-5",
                    help="Comma-separated K:steps:lr[:bs] rollout stages")
    ap.add_argument("--rollout-bs", type=int, default=16)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--load-in-ram", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", type=str, default="", help="a .pt checkpoint written by this script (loads its EMA weights)")
    ap.add_argument("--init-from", type=str, default="", help="start from released weights, e.g. nanocast_40m.safetensors")
    ap.add_argument("--stats-from", type=str, default="",
                    help="folder with the released stats.json: normalise with the pretraining statistics (use when fine-tuning)")
    ap.add_argument("--val-year", type=int, default=2021, help="year used for the quick validation rollouts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out_dir, "milestones"), exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device={device}, amp_dtype={amp_dtype}, preset={args.preset}, norm={args.norm}, two_step={args.two_step}", flush=True)

    with open(os.path.join(args.data_dir, "meta.json")) as f:
        meta = json.load(f)
    schema = make_schema(meta["levels"])
    n_prog = schema.n_prog
    h, w, n_steps = meta["h"], meta["w"], meta["n_steps"]
    data_shape = (n_steps, meta["n_channels"], h, w)
    data_path = os.path.join(args.data_dir, "data.fp16")

    static_z = np.load(os.path.join(args.data_dir, "static.npz"))
    stats_z = load_stats(args.data_dir, args.stats_from)
    if args.stats_from:
        print(f"Normalisation statistics from {args.stats_from}/stats.json (pretraining values)", flush=True)
    timestamps_s = np.load(os.path.join(args.data_dir, "timestamps_s.npy"))

    mm = np.memmap(data_path, dtype=np.float16, mode="r", shape=data_shape)
    if args.load_in_ram:
        t0 = time.time()
        data_arr = np.array(mm, copy=True)
        data_source = data_arr
        print(f"Loaded {data_arr.nbytes/1e9:.2f} GB into RAM in {time.time()-t0:.1f}s", flush=True)
    else:
        data_arr = mm
        data_source = data_path

    t0 = time.time()
    lats = static_z["latitude"]
    lons = static_z["longitude"]
    solar_arr = compute_toa_solar_np(timestamps_s, lats, lons).astype(np.float16)
    print(f"Precomputed solar array {solar_arr.shape} ({solar_arr.nbytes/1e6:.1f} MB) in {time.time()-t0:.2f}s", flush=True)

    sin_lat = np.broadcast_to(np.sin(np.deg2rad(lats))[:, None], (h, w)).astype(np.float32)
    cos_lat = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], (h, w)).astype(np.float32)
    static_4ch = torch.from_numpy(
        np.stack([static_z["orog_norm"], static_z["lsm"], sin_lat, cos_lat], axis=0)
    ).unsqueeze(0).to(device)

    mean_t = torch.from_numpy(stats_z["mean"]).view(1, n_prog, 1, 1).to(device)
    std_t = torch.from_numpy(stats_z["std"]).view(1, n_prog, 1, 1).to(device)
    diff_std_t = torch.from_numpy(stats_z["diff_std_norm"]).view(1, n_prog, 1, 1).to(device)
    lat_w = torch.from_numpy(static_z["lat_weights"]).to(device)
    ch_w = torch.from_numpy(schema.get_channel_loss_weights()).view(1, n_prog, 1, 1).to(device)
    spatial_ch_w = (ch_w * lat_w.view(1, 1, h, 1)).to(device)

    model = build_model(
        args.preset, h, w, norm_type=args.norm, diff_std_norm=diff_std_t,
        c_prog=n_prog, two_step=args.two_step,
    ).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"Model params: {nparams/1e6:.2f}M (c_prog={n_prog}, levels={schema.levels})", flush=True)

    if args.init_from:
        ck = load_checkpoint(args.init_from)
        sd = ck["ema"] if "ema" in ck else ck["model"]
        model.load_state_dict({k: v.to(device) for k, v in sd.items()})
        print(f"Initialised from {args.init_from}", flush=True)
    elif args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        sd = ck["ema"] if "ema" in ck else ck["model"]
        model.load_state_dict({k: v.to(device) for k, v in sd.items()})
        print(f"Resumed weights from {args.resume}", flush=True)

    ema = EMA(model, decay=args.ema_decay)
    ema_model = copy.deepcopy(model).eval()
    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model

    stages = [("stage1_k1", 1, args.stage1_steps, args.lr, args.batch_size)]
    if args.curriculum.strip():
        for spec in args.curriculum.split(","):
            parts = spec.strip().split(":")
            k_val = int(parts[0])
            stp = int(parts[1])
            lrs = float(parts[2])
            bs_k = int(parts[3]) if len(parts) >= 4 else max(4, args.rollout_bs // max(1, k_val // 4))
            stages.append((f"rollout_k{k_val}", k_val, stp, lrs, bs_k))

    max_k = max(s[1] for s in stages)
    train_idx, val_inits = build_split_indices(
        timestamps_s, meta["train_end"], val_year=args.val_year, max_k=max_k, two_step=args.two_step,
    )
    print(f"Train samples: {len(train_idx)} | Val inits ({args.val_year}): {len(val_inits)}", flush=True)

    log_path = os.path.join(args.out_dir, "train_log.jsonl")
    best_z500_5d = float("inf")
    global_step = 0
    t_start_all = time.time()
    nw = 0 if args.load_in_ram else args.num_workers

    for stage_name, k_steps, n_stage_steps, stage_lr, bs in stages:
        if n_stage_steps <= 0:
            continue
        print(f"\n=== Starting {stage_name}: K={k_steps}, steps={n_stage_steps}, lr={stage_lr}, bs={bs} ===", flush=True)
        ds = ERA5RolloutDataset(data_source, data_shape, solar_arr, train_idx, rollout_k=k_steps, two_step=args.two_step)
        dl_kwargs = dict(batch_size=bs, shuffle=True, num_workers=nw, pin_memory=(device.type == "cuda"), drop_last=True)
        if nw > 0:
            dl_kwargs["prefetch_factor"] = 4
            dl_kwargs["persistent_workers"] = True
        dl = DataLoader(ds, **dl_kwargs)
        it = iter(dl)

        opt = torch.optim.AdamW(model.parameters(), lr=stage_lr, weight_decay=0.05, betas=(0.9, 0.95))
        warmup = min(1000, max(20, n_stage_steps // 10))

        def lr_mult(step_i):
            if step_i < warmup:
                return (step_i + 1) / warmup
            prog = (step_i - warmup) / max(1, n_stage_steps - warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
        t_log = time.time()
        loss_acc = 0.0
        n_acc = 0

        for step_i in range(1, n_stage_steps + 1):
            try:
                seq, sol = next(it)
            except StopIteration:
                it = iter(dl)
                seq, sol = next(it)

            seq = seq.to(device=device, dtype=torch.float32, non_blocking=True)
            sol = sol.to(device=device, dtype=torch.float32, non_blocking=True)
            b = seq.shape[0]
            st = static_4ch.expand(b, -1, -1, -1)

            if args.two_step:
                prev = (seq[:, 0, :n_prog] - mean_t) / std_t
                cur = (seq[:, 1, :n_prog] - mean_t) / std_t
                # 5% cold-start dropout in Stage 1 so single-snapshot init also works gracefully
                if k_steps == 1:
                    drop_mask = (torch.rand(b, 1, 1, 1, device=device) < 0.05)
                    prev = torch.where(drop_mask, cur, prev)
                t_off = 2
            else:
                prev = None
                cur = (seq[:, 0, :n_prog] - mean_t) / std_t
                t_off = 1

            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            weight_sum = 0.0
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                for s in range(k_steps):
                    forc = torch.cat([st, sol[:, s:s + 1], sol[:, s + 1:s + 2]], dim=1)
                    pred_next, pred_tp = train_model(cur, forc, prev, use_checkpoint=(k_steps > 2))

                    target_next = (seq[:, s + t_off, :n_prog] - mean_t) / std_t
                    err = (pred_next - target_next) / diff_std_t
                    loss_prog = (err.pow(2) * spatial_ch_w).mean()

                    target_tp = tp_storage_to_model(seq[:, s + t_off, n_prog:n_prog + 1])
                    loss_tp = ((pred_tp - target_tp).pow(2) * lat_w.view(1, 1, h, 1)).mean()

                    sw = 1.0 / math.sqrt(s + 1)
                    total_loss = total_loss + sw * (loss_prog + 0.1 * loss_tp)
                    weight_sum += sw
                    if args.two_step:
                        prev = cur
                    cur = pred_next

                total_loss = total_loss / weight_sum

            total_loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            sched.step()
            ema.update(model)

            global_step += 1
            loss_acc += float(total_loss.detach())
            n_acc += 1

            if step_i % 200 == 0 or step_i == n_stage_steps or step_i == 1:
                dt = time.time() - t_log
                sps = n_acc / max(dt, 1e-3)
                print(
                    f"[{stage_name}] step {step_i}/{n_stage_steps} (g={global_step}) | "
                    f"loss={loss_acc/n_acc:.4f} | gn={grad_norm:.2f} | lr={sched.get_last_lr()[0]:.2e} | {sps:.2f} it/s",
                    flush=True,
                )
                with open(log_path, "a") as lf:
                    lf.write(json.dumps({
                        "stage": stage_name, "k": k_steps, "step": step_i, "global_step": global_step,
                        "loss": round(loss_acc / n_acc, 5), "grad_norm": round(grad_norm, 3),
                        "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t_start_all, 1),
                    }) + "\n")
                loss_acc = 0.0
                n_acc = 0
                t_log = time.time()

            if step_i % args.val_every == 0 or step_i == n_stage_steps:
                ema.apply_to(ema_model)
                val_max_s = min(40, len(data_arr) - int(val_inits.max()) - 1)
                if val_max_s >= 4:
                    val_metrics = quick_val_rollout(
                        ema_model, schema, data_arr, solar_arr, static_4ch, mean_t, std_t, lat_w,
                        val_inits, device, amp_dtype, two_step=args.two_step, max_steps=val_max_s,
                    )
                    print(f"  VAL (EMA, {args.val_year}): {json.dumps(val_metrics)}", flush=True)
                    with open(log_path, "a") as lf:
                        lf.write(json.dumps({"val": val_metrics, "stage": stage_name, "global_step": global_step}) + "\n")
                    payload = {
                        "model": model.state_dict(), "ema": ema.shadow, "args": vars(args),
                        "meta": meta, "val": val_metrics, "global_step": global_step,
                    }
                    torch.save(payload, os.path.join(args.out_dir, "latest.pt"))
                    z5d = val_metrics["Z500"].get("120h", val_metrics["Z500"].get("24h", float("inf")))
                    if z5d < best_z500_5d:
                        best_z500_5d = z5d
                        torch.save(payload, os.path.join(args.out_dir, "best.pt"))

        ms_path = os.path.join(args.out_dir, "milestones", f"{stage_name}_g{global_step}.pt")
        torch.save(
            {"model": model.state_dict(), "ema": ema.shadow, "args": vars(args), "meta": meta, "global_step": global_step},
            ms_path,
        )
        print(f"Saved milestone {ms_path}", flush=True)

    from safetensors.torch import save_file
    final = os.path.join(args.out_dir, "final_ema.safetensors")
    save_file({k: v.float().contiguous() for k, v in ema.shadow.items()}, final, metadata={"base_model": "udgamlabs/NanoCast-40M", "global_step": str(global_step)})
    print(f"Saved {final} (EMA weights; export to ONNX with export_onnx.py)", flush=True)
    print(f"Training complete in {(time.time()-t_start_all)/60:.1f} min. Best val Z500 5d={best_z500_5d:.2f}", flush=True)


if __name__ == "__main__":
    main()
