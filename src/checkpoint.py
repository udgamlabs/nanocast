"""Load NanoCast weights from either format: the released nanocast_40m.safetensors, or a .pt checkpoint written by train.py.

Both come back shaped like train.py's .pt payload ({"ema", "args", "meta"}), so export_onnx.py and eval_wb2.py take either.
"""
import json
import os

import numpy as np
import torch

# NanoCast-40M as released: the training arguments the network needs to be rebuilt, and its grid.
RELEASED_ARGS = {"preset": "g2_40m_v2", "norm": "bn", "two_step": True}
RELEASED_META = {"h": 121, "w": 240, "levels": [1000, 925, 850, 700, 500, 300, 200, 100]}


def load_checkpoint(path: str, map_location="cpu") -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return {"ema": load_file(path, device=str(map_location)), "args": dict(RELEASED_ARGS), "meta": dict(RELEASED_META)}
    return torch.load(path, map_location=map_location, weights_only=False)


def load_stats(data_dir: str, stats_from: str = "") -> dict:
    """Normalisation statistics. Pass stats_from (the folder with the released stats.json) to use the pretraining values;
    a data folder made for another period has its own stats.npz, which the released weights were not trained with."""
    if stats_from:
        with open(os.path.join(stats_from, "stats.json")) as f:
            return {k: np.asarray(v, dtype=np.float32) for k, v in json.load(f).items()}
    return dict(np.load(os.path.join(data_dir, "stats.npz")))
