"""SphereUNetFast: WebGPU-verified spherical neural global weather forecasting model.

Properties checked in Chrome WebGPU on Apple silicon:
- Explicit positive-index spherical padding (`sphere_pad_v2`): circular longitude wrap +
  across-pole 180-deg longitude shift. Zero WebGPU Slice kernel errors.
- Supports both 64x32 and 240x121 via clean H padding to multiple of 8.
- Light full-res stage (C0=48, 1 block) + high-capacity mid/deep stages + global bottleneck
  self-attention -> 31M params = 62.6 MB FP16 ONNX = 2.00s for 40 steps in Chrome WebGPU.
- Predicts residual 6-hour tendency scaled by registered `diff_std` buffer + diagnostic TP6h.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sphere_pad_v2(x: torch.Tensor, p: int) -> torch.Tensor:
    """WebGPU-safe spherical padding: across-pole 180-deg shift (lat) + circular wrap (lon)."""
    if p == 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    half = w // 2
    if p == 1:
        n_row = torch.cat([x[:, :, 1:2, half:w], x[:, :, 1:2, 0:half]], dim=-1)
        s_row = torch.cat([x[:, :, h - 2:h - 1, half:w], x[:, :, h - 2:h - 1, 0:half]], dim=-1)
        x = torch.cat([n_row, x, s_row], dim=-2)
    else:
        n_rows = [torch.cat([x[:, :, i:i + 1, half:w], x[:, :, i:i + 1, 0:half]], dim=-1) for i in range(p, 0, -1)]
        s_rows = [torch.cat([x[:, :, h - 1 - i:h - i, half:w], x[:, :, h - 1 - i:h - i, 0:half]], dim=-1) for i in range(1, p + 1)]
        x = torch.cat(n_rows + [x] + s_rows, dim=-2)
    x = torch.cat([x[:, :, :, w - p:w], x, x[:, :, :, 0:p]], dim=-1)
    return x


class SphereConv2d(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, bias: bool = True):
        super().__init__()
        self.p = k // 2
        self.conv = nn.Conv2d(c_in, c_out, k, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(sphere_pad_v2(x, self.p))


class ChannelLayerNorm(nn.Module):
    """WebGPU-friendly channels-first LayerNorm (normalize over C at each grid point)."""
    def __init__(self, c: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, c, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.w + self.b


class ResBlockFast(nn.Module):
    def __init__(self, c: int, norm_type: str = "ln", drop_path: float = 0.0):
        super().__init__()
        make_norm = (lambda ch: ChannelLayerNorm(ch)) if norm_type == "ln" else (lambda ch: nn.BatchNorm2d(ch))
        self.norm1 = make_norm(c)
        self.conv1 = SphereConv2d(c, c, k=3, bias=(norm_type == "ln"))
        self.norm2 = make_norm(c)
        self.conv2 = SphereConv2d(c, c, k=3, bias=(norm_type == "ln"))
        self.act = nn.GELU()
        # Small LayerScale init stabilizes deep residual training & multi-step rollout
        self.gamma = nn.Parameter(torch.full((1, c, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h * self.gamma


class BottleneckAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: int = 3):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )
        self.ls1 = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.ls2 = nn.Parameter(torch.full((1, 1, dim), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(out) * self.ls1
        x = x + self.mlp(self.norm2(x)) * self.ls2
        return x


class SphereUNetFast(nn.Module):
    def __init__(
        self,
        img_h: int = 32,
        img_w: int = 64,
        c_prog: int = 29,
        c_forc: int = 6,
        c_diag: int = 1,
        dims=(48, 144, 288, 448),
        blocks_per_stage=(1, 2, 3, 2),
        attn_layers: int = 6,
        attn_heads: int = 8,
        norm_type: str = "ln",
        diff_std_norm: torch.Tensor | None = None,
        two_step: bool = False,
    ):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.c_prog = c_prog
        self.c_forc = c_forc
        self.c_diag = c_diag
        self.two_step = two_step

        n_down = len(dims) - 1
        div = 2 ** n_down
        pad_h = (div - (img_h % div)) % div
        self.pad_top = pad_h // 2
        self.pad_bot = pad_h - self.pad_top
        self.padded_h = img_h + pad_h
        assert img_w % div == 0, f"img_w={img_w} must be divisible by {div}"

        bot_h = self.padded_h // div
        bot_w = img_w // div

        c_in = (2 * c_prog if two_step else c_prog) + c_forc
        c_out = c_prog + c_diag

        self.stem = SphereConv2d(c_in, dims[0], k=3)
        self.enc = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(len(dims)):
            self.enc.append(nn.Sequential(*[ResBlockFast(dims[i], norm_type=norm_type) for _ in range(blocks_per_stage[i])]))
            if i < n_down:
                self.downs.append(nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2))

        bdim = dims[-1]
        self.bot_pos = nn.Parameter(torch.randn(1, bot_h * bot_w, bdim) * 0.02)
        self.bot_attn = nn.Sequential(*[BottleneckAttentionBlock(bdim, heads=attn_heads, mlp_ratio=3) for _ in range(attn_layers)])

        self.ups = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(n_down, 0, -1):
            self.ups.append(nn.Conv2d(dims[i] + dims[i - 1], dims[i - 1], kernel_size=1))
            self.dec.append(nn.Sequential(*[ResBlockFast(dims[i - 1], norm_type=norm_type) for _ in range(blocks_per_stage[i - 1])]))

        self.head = nn.Sequential(
            ChannelLayerNorm(dims[0]) if norm_type == "ln" else nn.BatchNorm2d(dims[0]),
            nn.GELU(),
            SphereConv2d(dims[0], c_out, k=3),
        )
        # Zero-init final head conv so initial forecast starts near exact persistence!
        nn.init.zeros_(self.head[-1].conv.weight)
        nn.init.zeros_(self.head[-1].conv.bias)

        if diff_std_norm is None:
            ds = torch.ones(1, c_prog, 1, 1)
        else:
            ds = diff_std_norm.view(1, c_prog, 1, 1).float()
        self.register_buffer("diff_std", ds)

    def _forward_core(self, x_prog: torch.Tensor, x_forc: torch.Tensor, x_prev: torch.Tensor | None = None):
        if self.two_step:
            dx = (x_prog - x_prev) if x_prev is not None else torch.zeros_like(x_prog)
            x = torch.cat([x_prog, dx, x_forc], dim=1)
        else:
            x = torch.cat([x_prog, x_forc], dim=1)
        if self.pad_top > 0 or self.pad_bot > 0:
            x = F.pad(x, (0, 0, self.pad_top, self.pad_bot), mode="replicate")
        h = self.stem(x)
        skips = []
        for i, stage in enumerate(self.enc):
            h = stage(h)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)
        b, c, hh, ww = h.shape
        tok = h.flatten(2).transpose(1, 2) + self.bot_pos
        tok = self.bot_attn(tok)
        h = tok.transpose(1, 2).reshape(b, c, hh, ww)
        for i, (up_proj, stage) in enumerate(zip(self.ups, self.dec)):
            h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
            h = torch.cat([h, skips[-(i + 1)]], dim=1)
            h = stage(up_proj(h))
        out = self.head(h)
        if self.pad_top > 0 or self.pad_bot > 0:
            out = out[:, :, self.pad_top:self.pad_top + self.img_h, :]
        delta_scaled = out[:, :self.c_prog] * self.diff_std
        next_prog = x_prog + delta_scaled
        diag_tp = F.softplus(out[:, self.c_prog:])
        return next_prog, diag_tp

    def forward(
        self,
        x_prog: torch.Tensor,
        x_forc: torch.Tensor,
        x_prev: torch.Tensor | None = None,
        use_checkpoint: bool = False,
    ):
        if use_checkpoint and self.training:
            if self.two_step:
                return checkpoint(self._forward_core, x_prog, x_forc, x_prev, use_reentrant=False)
            return checkpoint(self._forward_core, x_prog, x_forc, use_reentrant=False)
        return self._forward_core(x_prog, x_forc, x_prev)


def build_model(
    preset: str,
    img_h: int,
    img_w: int,
    norm_type: str = "ln",
    diff_std_norm=None,
    c_prog: int = 29,
    two_step: bool = False,
) -> SphereUNetFast:
    presets = {
        # Fast 64x32 trial model (~11.7M params, super fast)
        "g1_12m": dict(dims=(48, 96, 192, 320), blocks_per_stage=(1, 2, 2, 2), attn_layers=4, attn_heads=8),
        # 240x121, 2.00 s target (31.1M params, 62.6 MB FP16 ONNX)
        "g2_32m": dict(dims=(48, 144, 288, 448), blocks_per_stage=(1, 2, 3, 2), attn_layers=6, attn_heads=8),
        # 240x121, 2.25 s higher-capacity target (39.7M params, 79.8 MB FP16 ONNX)
        "g2_40m": dict(dims=(48, 160, 320, 512), blocks_per_stage=(1, 2, 3, 2), attn_layers=6, attn_heads=8),
        # Released NanoCast-40M (8-level + 2-step, wider stem=64 -> 39.86M params, 80.14 MB FP16 ONNX, 2.36s WebGPU)
        "g2_40m_v2": dict(dims=(64, 160, 320, 512), blocks_per_stage=(1, 2, 3, 2), attn_layers=6, attn_heads=8),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset {preset}; choose from {list(presets)}")
    return SphereUNetFast(
        img_h=img_h,
        img_w=img_w,
        c_prog=c_prog,
        norm_type=norm_type,
        diff_std_norm=diff_std_norm,
        two_step=two_step,
        **presets[preset],
    )
