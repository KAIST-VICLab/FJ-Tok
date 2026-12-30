"""Multimodal Diffusion Transformer (MMDiT, Esser et al., 2024) of the controlled study, with the two
block types of FLUX (Labs, 2025).

  * ``DoubleStreamBlock`` -- separate layers for motion and text tokens, joint attention over both
  * ``SingleStreamBlock`` -- shared layers for the concatenated text and motion tokens

The flow timestep and the pooled CLIP text condition every block through adaLN. Motion tokens carry a
rotary embedding of the latent time and a learned embedding of the joint group. Text tokens are not
rotated.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal embedding of a scalar flow time in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def apply_rope(q, k, cos, sin):
    """q, k: [B, H, N, hd]; cos, sin: [N, hd // 2]."""
    cos_ = cos.repeat_interleave(2, dim=-1)[None, None]
    sin_ = sin.repeat_interleave(2, dim=-1)[None, None]

    def rot(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([-x2, x1], dim=-1).flatten(-2)

    return q * cos_ + rot(q) * sin_, k * cos_ + rot(k) * sin_


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.normalize(x, dim=-1) * (self.scale * (x.shape[-1] ** 0.5))


class Modulation(nn.Module):
    """adaLN modulation from the conditioning vector -> (shift, scale, gate) per sub-layer."""

    def __init__(self, dim, n):
        super().__init__()
        self.n = n
        self.lin = nn.Linear(dim, 3 * n * dim)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, vec):
        out = self.lin(F.silu(vec))[:, None, :].chunk(3 * self.n, dim=-1)
        return [(out[3 * i], out[3 * i + 1], out[3 * i + 2]) for i in range(self.n)]


class DoubleStreamBlock(nn.Module):
    """Per-stream modulation and projections; joint attention across motion + text tokens."""

    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        mh = int(dim * mlp_ratio)
        for p in ("motion", "text"):
            setattr(self, f"{p}_norm1", nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6))
            setattr(self, f"{p}_qkv", nn.Linear(dim, 3 * dim, bias=False))
            setattr(self, f"{p}_qn", RMSNorm(self.hd))
            setattr(self, f"{p}_kn", RMSNorm(self.hd))
            setattr(self, f"{p}_proj", nn.Linear(dim, dim, bias=False))
            setattr(self, f"{p}_norm2", nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6))
            setattr(self, f"{p}_mlp",
                    nn.Sequential(nn.Linear(dim, mh), nn.GELU(), nn.Linear(mh, dim)))
        self.mod_motion = Modulation(dim, 2)
        self.mod_text = Modulation(dim, 2)

    def _qkv(self, x, qkv, qn, kn):
        B, L, _ = x.shape
        q, k, v = qkv(x).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        return qn(q), kn(k), v

    def forward(self, motion, text, cos, sin, vec, attn_mask):
        (m1, m2), (t1, t2) = self.mod_motion(vec), self.mod_text(vec)

        def mod(x, m):
            sh, sc, _ = m
            return (1 + sc) * x + sh

        mq, mk, mv = self._qkv(mod(self.motion_norm1(motion), m1), self.motion_qkv,
                               self.motion_qn, self.motion_kn)
        tq, tk, tv = self._qkv(mod(self.text_norm1(text), t1), self.text_qkv,
                               self.text_qn, self.text_kn)
        mq, mk = apply_rope(mq, mk, cos, sin)                    # RoPE on motion tokens only
        q = torch.cat([tq, mq], dim=2)
        k = torch.cat([tk, mk], dim=2)
        v = torch.cat([tv, mv], dim=2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask)   # joint attention
        Lt = text.shape[1]
        to, mo = o[:, :, :Lt], o[:, :, Lt:]
        mo = mo.transpose(1, 2).reshape(motion.shape)
        to = to.transpose(1, 2).reshape(text.shape)
        motion = motion + m1[2] * self.motion_proj(mo)
        text = text + t1[2] * self.text_proj(to)
        motion = motion + m2[2] * self.motion_mlp(mod(self.motion_norm2(motion), m2))
        text = text + t2[2] * self.text_mlp(mod(self.text_norm2(text), t2))
        return motion, text


class SingleStreamBlock(nn.Module):
    """Concatenated [text, motion] tokens, one modulation, joint attention."""

    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        mh = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.qn = RMSNorm(self.hd)
        self.kn = RMSNorm(self.hd)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, mh), nn.GELU(), nn.Linear(mh, dim))
        self.mod = Modulation(dim, 2)

    def forward(self, x, cos, sin, vec, attn_mask):
        m1, m2 = self.mod(vec)

        def mod(h, m):
            sh, sc, _ = m
            return (1 + sc) * h + sh

        B, L, _ = x.shape
        h = mod(self.norm1(x), m1)
        q, k, v = self.qkv(h).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(self.qn(q), self.kn(k), cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask).transpose(1, 2).reshape(B, L, -1)
        x = x + m1[2] * self.proj(o)
        x = x + m2[2] * self.mlp(mod(self.norm2(x), m2))
        return x


class MMDiT(nn.Module):
    """[B, T', G, C] -> velocity [B, T', G, C]."""

    def __init__(self, latent_ch, num_groups, dim=384, heads=6, depth_double=4, depth_single=4,
                 mlp_ratio=3.0, text_dim=512, pooled_dim=512, rope_theta=10000.0):
        super().__init__()
        self.G = num_groups
        self.dim = dim
        self.heads = heads
        self.rope_theta = rope_theta
        self.in_proj = nn.Linear(latent_ch, dim)
        self.joint_pe = nn.Parameter(torch.zeros(num_groups, dim))
        nn.init.normal_(self.joint_pe, std=0.02)
        self.text_in = nn.Linear(text_dim, dim)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pooled_proj = nn.Linear(pooled_dim, dim)
        self.double_blocks = nn.ModuleList(
            [DoubleStreamBlock(dim, heads, mlp_ratio) for _ in range(depth_double)])
        self.single_blocks = nn.ModuleList(
            [SingleStreamBlock(dim, heads, mlp_ratio) for _ in range(depth_single)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.ada_out[-1].weight)
        nn.init.zeros_(self.ada_out[-1].bias)
        self.out = nn.Linear(dim, latent_ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _rope(self, Lt, Tp, device, dtype):
        half = self.dim // self.heads // 2
        inv = 1.0 / (self.rope_theta ** (torch.arange(0, half, device=device,
                                                      dtype=torch.float32) / half))
        tidx = torch.arange(Tp, device=device).repeat_interleave(self.G)   # T'-major, G-minor
        tidx = torch.cat([torch.zeros(Lt, device=device), tidx])           # text tokens -> 0
        freqs = torch.outer(tidx, inv)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)

    def forward(self, z, t, text_tokens, text_pooled, text_mask=None, len_mask=None):
        B, Tp, G, C = z.shape
        assert G == self.G, f"latent has {G} groups, generator was built for {self.G}"
        motion = (self.in_proj(z) + self.joint_pe[None, None]).reshape(B, Tp * G, self.dim)
        text = self.text_in(text_tokens)
        Lt = text.shape[1]
        if text_mask is None:
            text_mask = z.new_ones(B, Lt)
        if len_mask is None:
            len_mask = z.new_ones(B, Tp)
        attn_mask = torch.cat([text_mask.bool(), len_mask.bool().repeat_interleave(G, dim=1)],
                              dim=1)[:, None, None]                        # [B, 1, 1, Lt + T'G]
        vec = self.t_mlp(timestep_embedding(t, self.dim)) + self.pooled_proj(text_pooled)
        cos, sin = self._rope(Lt, Tp, z.device, z.dtype)
        for blk in self.double_blocks:
            motion, text = blk(motion, text, cos[Lt:], sin[Lt:], vec, attn_mask)
        x = torch.cat([text, motion], dim=1)
        for blk in self.single_blocks:
            x = blk(x, cos, sin, vec, attn_mask)
        motion = x[:, Lt:]
        sh, sc = self.ada_out(vec).chunk(2, dim=-1)
        motion = self.norm_out(motion) * (1 + sc[:, None, :]) + sh[:, None, :]
        return self.out(motion).reshape(B, Tp, G, C)


def build(cfg, latent_shape):
    _, G, C = latent_shape
    g = cfg.generator
    return MMDiT(latent_ch=C, num_groups=G, dim=g.width, heads=g.num_heads,
                 depth_double=g.double_stream_blocks, depth_single=g.single_stream_blocks,
                 mlp_ratio=g.mlp_ratio)
