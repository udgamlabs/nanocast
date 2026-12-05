"""Export a trained NanoCast checkpoint (EMA weights) to monolithic FP16 ONNX and verify parity."""
import argparse
import os

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from checkpoint import load_checkpoint
from model import build_model
from physics import N_FORC, make_schema


class TwoStepExportWrapper(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x_prog: torch.Tensor, x_prev: torch.Tensor, x_forc: torch.Tensor):
        return self.core(x_prog, x_forc, x_prev, use_checkpoint=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="nanocast_40m.safetensors or a .pt checkpoint from train.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ck = load_checkpoint(args.ckpt)
    targs = ck["args"]
    meta = ck["meta"]
    schema = make_schema(meta["levels"])
    n_prog = schema.n_prog
    two_step = bool(targs.get("two_step", False))
    h, w = meta["h"], meta["w"]

    model = build_model(
        targs["preset"], h, w, norm_type=targs["norm"], c_prog=n_prog, two_step=two_step,
    )
    sd = ck["ema"] if "ema" in ck else ck["model"]
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.eval().half()

    xp = torch.randn(1, n_prog, h, w).half()
    xf = torch.randn(1, N_FORC, h, w).half()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if two_step:
        xprev = torch.randn(1, n_prog, h, w).half()
        wrap = TwoStepExportWrapper(model).eval().half()
        torch.onnx.export(
            wrap,
            (xp, xprev, xf),
            args.out,
            input_names=["x_prog", "x_prev", "x_forc"],
            output_names=["next_prog", "diag"],
            opset_version=18,
            dynamo=False,
        )
        with torch.no_grad():
            yp, yd = wrap(xp, xprev, xf)
        feeds = {"x_prog": xp.numpy(), "x_prev": xprev.numpy(), "x_forc": xf.numpy()}
    else:
        torch.onnx.export(
            model,
            (xp, xf),
            args.out,
            input_names=["x_prog", "x_forc"],
            output_names=["next_prog", "diag"],
            opset_version=18,
            dynamo=False,
        )
        with torch.no_grad():
            yp, yd = model(xp, xf)
        feeds = {"x_prog": xp.numpy(), "x_forc": xf.numpy()}

    mb = os.path.getsize(args.out) / 1e6
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    op, od = sess.run(None, feeds)
    diff_p = float(np.max(np.abs(yp.numpy() - op)))
    diff_d = float(np.max(np.abs(yd.numpy() - od)))
    print(f"Exported {args.out}: {mb:.2f} MB (two_step={two_step}, c_prog={n_prog}) | parity max_diff prog={diff_p:.2e}, diag={diff_d:.2e}")


if __name__ == "__main__":
    main()
