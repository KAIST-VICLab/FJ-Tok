"""Naive Diffusion Transformer (DiT, Peebles and Xie, 2023) of the controlled study.

The latent ``[B, T', G, C]`` is flattened to ``T' * G`` tokens (T'-major, G-minor) with a learned
absolute position each. The flow timestep and the pooled CLIP text condition every block through
adaLN-zero, the CLIP token embeddings through cross-attention.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal embedding of a scalar flow time in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class DiTBlock(nn.Module):
    """adaLN-zero self-attention + cross-attention to text + MLP."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, cond, ctx, x_pad=None, ctx_pad=None):
        """``x_pad`` and ``ctx_pad`` are True on the latent and text tokens to ignore."""
        (sa_sh, sa_sc, sa_g, ca_sh, ca_sc, ca_g,
         ml_sh, ml_sc, ml_g) = self.ada(cond).chunk(9, dim=-1)

        def mod(h, sh, sc):
            return h * (1 + sc.unsqueeze(1)) + sh.unsqueeze(1)

        h = mod(self.norm1(x), sa_sh, sa_sc)
        x = x + sa_g.unsqueeze(1) * self.self_attn(h, h, h, key_padding_mask=x_pad,
                                                   need_weights=False)[0]
        h = mod(self.norm2(x), ca_sh, ca_sc)
        x = x + ca_g.unsqueeze(1) * self.cross_attn(h, ctx, ctx, key_padding_mask=ctx_pad,
                                                    need_weights=False)[0]
        h = mod(self.norm3(x), ml_sh, ml_sc)
        x = x + ml_g.unsqueeze(1) * self.mlp(h)
        return x


class DiT(nn.Module):
    """[B, T', G, C] -> velocity [B, T', G, C].

    Args:
        latent_ch: C, the tokenizer's channel count.
        max_tokens: size of the learned positional table; must be >= T' * G.
    """

    def __init__(self, latent_ch, dim=384, depth=8, heads=6, mlp_ratio=4.0,
                 text_dim=512, pooled_dim=512, max_tokens=49 * 7):
        super().__init__()
        self.dim = dim
        self.max_tokens = max_tokens
        self.in_proj = nn.Linear(latent_ch, dim)
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pooled_proj = nn.Linear(pooled_dim, dim)
        self.ctx_proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.ada_out[-1].weight)
        nn.init.zeros_(self.ada_out[-1].bias)
        self.out = nn.Linear(dim, latent_ch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, t, text_tokens, text_pooled, text_mask=None, len_mask=None):
        B, Tp, G, C = z.shape
        assert Tp * G <= self.max_tokens, (
            f"latent grid {Tp}x{G} = {Tp * G} tokens exceeds max_tokens={self.max_tokens}")
        x = self.in_proj(z.reshape(B, Tp * G, C)) + self.pos[:, :Tp * G]
        cond = self.t_mlp(timestep_embedding(t, self.dim)) + self.pooled_proj(text_pooled)
        ctx = self.ctx_proj(text_tokens)
        x_pad = None if len_mask is None else ~len_mask.bool().repeat_interleave(G, dim=1)
        ctx_pad = None if text_mask is None else ~text_mask.bool()
        for blk in self.blocks:
            x = blk(x, cond, ctx, x_pad, ctx_pad)
        sh, sc = self.ada_out(cond).chunk(2, dim=-1)
        x = self.norm_out(x) * (1 + sc.unsqueeze(1)) + sh.unsqueeze(1)
        return self.out(x).reshape(B, Tp, G, C)


def build(cfg, latent_shape):
    Tp, G, C = latent_shape
    g = cfg.generator
    return DiT(latent_ch=C, dim=g.width, depth=g.num_blocks, heads=g.num_heads,
               mlp_ratio=g.mlp_ratio, max_tokens=Tp * G)
