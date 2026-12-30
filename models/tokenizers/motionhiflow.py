"""MotionHiFlow (CVPR'26), graph-pooling VAE, continuous latent T/4 x 6 x 16.

The VAE is imported from https://github.com/ai-lh/MotionHiFlow under
``${reference_root}/MotionHiFlow`` and built from the ``config.yaml`` of its run directory. This file
also holds the scale and shift that MotionHiFlow applies to its latents.
"""
from __future__ import annotations

import importlib
import os.path as osp
import sys
import types

import torch
import yaml

from models.tokenizers.common import (MotionTokenizer, bridge_from_cfg, load_checkpoint,
                                      official_namespace, official_root, temporal_latent_len)


def _install_package_stubs(root):
    """Register the packages of the VAE without running ``src/utils/__init__.py``, which also imports
    the rendering code."""
    if "src" in sys.modules:
        return
    src = osp.join(root, "src")
    for name, path in (("src", src), ("src.utils", osp.join(src, "utils")),
                       ("src.arch", osp.join(src, "arch")),
                       ("src.arch.vae", osp.join(src, "arch", "vae"))):
        mod = types.ModuleType(name)
        mod.__path__ = [path]
        sys.modules[name] = mod
    deco = importlib.import_module("src.utils.decorator")
    sys.modules["src.utils"].capture_init_kwargs = deco.capture_init_kwargs


class MotionHiFlowTokenizer(MotionTokenizer):
    is_discrete = False

    def __init__(self, opt, reference_root, bridge, source_config):
        super().__init__()
        root = official_root(reference_root, "MotionHiFlow")
        with official_namespace(reference_root, "MotionHiFlow"):
            _install_package_stubs(root)
            from src.arch.vae.model import VAE                                      # official

        assert source_config, (
            "MotionHiFlow is built from the config.yaml of its run directory. Pass that of your run "
            "with --set tokenizer.source_config=<run>/config.yaml")
        with open(source_config, encoding="utf-8") as f:
            kw = yaml.safe_load(f)
        kw.pop("_target_", None)
        self.m = VAE(**kw)
        self.opt = opt
        self.bridge = bridge
        self.n_groups_ = int(kw["num_joints"][-1])

    @torch.no_grad()
    def encode(self, motion, lengths=None):
        h = self.m.proj_in(self.m.encoder(self.m.m_enc(self.bridge.to_other(motion.float()))))
        mu, _ = h.chunk(2, dim=-1)
        if self.m.scale_factor is not None and self.m.shift_factor is not None:
            mu = (mu - self.m.shift_factor) * self.m.scale_factor
        return mu

    @torch.no_grad()
    def decode(self, latent, lengths=None):
        return self.bridge.to_ours(self.m.decode(latent))          # undoes scale and shift itself

    def latent_shape(self, num_frames: int):
        return temporal_latent_len(num_frames), self.n_groups_, int(self.opt.latent_dim)


def build(cfg, ckpt=None) -> MotionHiFlowTokenizer:
    from models import flat_opt

    model = MotionHiFlowTokenizer(flat_opt(cfg), cfg._roots["reference_root"], bridge_from_cfg(cfg),
                                  cfg.tokenizer.source_config)
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        # the checkpoint also contains optimizer and EMA tensors
        missing, _ = model.m.load_state_dict(load_checkpoint(path), strict=False)
        if missing:
            raise RuntimeError(f"MotionHiFlow checkpoint is missing keys: {list(missing)[:8]}")
    return model.freeze()
