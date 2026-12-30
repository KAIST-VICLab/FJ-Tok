"""What the two generators of the controlled study share: objective, sampler and text encoder.

Rectified flow::

    z_t     = r * noise + (1 - r) * z_0 ,   r ~ U(0, 1)
    target  = z_0 - noise
    loss    = MSE(model(z_t, r, text), target)          (on valid latent frames)

Sampling integrates the ODE from r=1 to r=0 with Euler steps and classifier-free guidance,
``v = v_uncond + cfg * (v_cond - v_uncond)``.

Masks are 1 on valid entries. ``mask`` [B, L] marks the text tokens and ``len_mask`` [B, T'] the latent
frames of each clip. The generators do not attend to the other positions.
"""
from __future__ import annotations

import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMatching:
    """Rectified-flow training objective and Euler sampler with classifier-free guidance."""

    @staticmethod
    def loss(model, z0, tok, pooled, mask, len_mask=None):
        B = z0.shape[0]
        noise = torch.randn_like(z0)
        r = torch.rand(B, device=z0.device)
        rr = r.view(B, 1, 1, 1)
        zt = rr * noise + (1 - rr) * z0
        v_target = z0 - noise
        v_pred = model(zt, r, tok, pooled, mask, len_mask)
        if len_mask is None:
            return F.mse_loss(v_pred, v_target)
        w = len_mask[:, :, None, None]
        err = (v_pred - v_target) ** 2 * w
        return err.sum() / w.expand_as(err).sum().clamp(min=1.0)

    @staticmethod
    @torch.no_grad()
    def sample(model, shape, tok, pooled, mask, tok_u, pooled_u, mask_u, len_mask=None,
               steps=12, cfg=4.5, device="cuda"):
        """``tok_u``, ``pooled_u`` and ``mask_u`` encode the empty caption."""
        z = torch.randn(shape, device=device)
        sig = torch.linspace(1, 0, steps + 1, device=device)
        for i in range(steps):
            t = sig[i].expand(shape[0])
            vc = model(z, t, tok, pooled, mask, len_mask)
            vu = model(z, t, tok_u, pooled_u, mask_u, len_mask)
            z = z + (sig[i] - sig[i + 1]) * (vu + cfg * (vc - vu))
        return z


class FrozenCLIP(nn.Module):
    """Frozen CLIP ViT-B/32 text encoder with its native context length of 77 tokens."""

    def __init__(self, name="openai/clip-vit-base-patch32", max_len=77):
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer

        self.tok = CLIPTokenizer.from_pretrained(name)
        self.model = CLIPTextModel.from_pretrained(name).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.max_len = max_len

    @torch.no_grad()
    def encode(self, texts, device="cpu", drop=0.0):
        """Token embeddings [B, L, 512], pooled embedding [B, 512] and token mask [B, L]. Each text is
        replaced by the empty string with probability ``drop``."""
        if drop:
            texts = ["" if torch.rand(1).item() < drop else t for t in texts]
        b = self.tok(texts, padding="max_length", truncation=True, max_length=self.max_len,
                     return_tensors="pt").to(device)
        out = self.model(**b)
        return out.last_hidden_state, out.pooler_output, b.attention_mask


def build_generator(cfg, latent_shape):
    """The generator ``cfg.generator.arch`` ("dit" | "mmdit") for a ``(T', G, C)`` latent."""
    arch = cfg.generator.arch
    if arch not in ("dit", "mmdit"):
        raise ValueError(f"unknown generator arch '{arch}'; expected 'dit' or 'mmdit'")
    return importlib.import_module(f"models.generators.{arch}").build(cfg, latent_shape)


__all__ = ["FlowMatching", "FrozenCLIP", "build_generator"]
