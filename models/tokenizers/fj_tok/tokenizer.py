"""FJ-Tok (Feature-Grouped Joint-Time Tokenizer), continuous latent T/4 x 7 x 32.

FJ-Tok is the SALAD VAE (https://github.com/seokhyeonhong/salad) with two of its modules replaced:

    MotionEncoder / MotionDecoder   ->  FGE / FGEHead   (fge.py)
    residual ST-conv blocks         ->  ResCJTBlock     (cjtconv.py)

The encoder-decoder layout, the posterior and the training recipe are SALAD's. Its code is imported
from the official repository.
"""
from __future__ import annotations

import torch.nn as nn

from models.tokenizers.common import (MotionTokenizer, bridge_from_cfg, load_checkpoint,
                                      temporal_latent_len)
from models.tokenizers.salad import build_official_vae, official_res_stconv
from .cjtconv import ResCJTBlock, adjacency_from_edges
from .fge import FGE, FGEHead, pose_dim_for


class _FGEEncoderAdapter(nn.Module):
    """FGE behind SALAD's MotionEncoder interface: [B, T, D] -> [B, T, J, ch]."""

    def __init__(self, opt):
        super().__init__()
        self.m = FGE(opt.latent_dim, opt.joints_num, opt.contact_joints, opt.refine_layers)

    def forward(self, x):
        return self.m(x).permute(0, 2, 3, 1)


class _FGEDecoderAdapter(nn.Module):
    """FGEHead behind SALAD's MotionDecoder interface: [B, T, J, ch] -> [B, T, D]."""

    def __init__(self, opt):
        super().__init__()
        self.m = FGEHead(opt.latent_dim, opt.joints_num, opt.contact_joints, opt.refine_layers)

    def forward(self, x):
        return self.m(x.permute(0, 3, 1, 2))


class _CJTBlockAdapter(nn.Module):
    """ResCJTBlock behind SALAD's residual ST-conv interface: [B, T, J, ch] in and out."""

    def __init__(self, edges, ch, kernel):
        super().__init__()
        self.block = ResCJTBlock(ch, adjacency_from_edges(edges), kernel)

    def forward(self, x):
        return self.block(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def insert_fge(vae, opt):
    """Replace the joint-wise embedding and readout of a SALAD VAE by FGE."""
    vae.motion_enc = _FGEEncoderAdapter(opt)
    vae.motion_dec = _FGEDecoderAdapter(opt)


def insert_cjtconv(vae, opt, res_stconv):
    """Replace every residual ST-conv block of a SALAD VAE by a ``ResCJTBlock`` on the same skeleton
    level. ``res_stconv`` is SALAD's class of these blocks."""
    enc, dec = vae.conv_enc, vae.conv_dec
    n_levels = len(enc.layers)
    replaced = 0
    for i in range(n_levels):
        for seq, edges in ((enc.layers[i], enc.edge_list[i]),
                           (dec.layers[i], enc.edge_list[n_levels - 1 - i])):
            for k, m in enumerate(seq):
                if isinstance(m, res_stconv):
                    seq[k] = _CJTBlockAdapter(edges, opt.latent_dim, opt.kernel_size)
                    replaced += 1
    assert replaced, "found no residual ST-conv block of SALAD to replace"


class FJTok(MotionTokenizer):
    """The SALAD VAE with the FGE / CJTConv switches applied.

    Args:
        opt: flat namespace with the options of the SALAD VAE (``dataset_name``, ``joints_num``,
            ``pose_dim``, ``latent_dim``, ``contact_joints``, ``n_layers``, ``n_extra_layers``,
            ``kernel_size``, ``norm``, ``activation``, ``dropout``, ``window_size``), the switches
            ``fge`` and ``cjtconv``, and ``refine_layers``.
        reference_root: directory containing the ``SALAD`` repository.
        bridge: ``NormalizationBridge`` to the space the tokenizer is trained in.
        skeleton: ``cfg.data.skeleton`` block, used for the 52 joints of Motion-X++.
    """

    is_discrete = False

    def __init__(self, opt, reference_root, bridge, skeleton=None):
        super().__init__()
        assert opt.pose_dim == pose_dim_for(opt.joints_num), (
            f"config pose_dim={opt.pose_dim} disagrees with the feature layout for "
            f"J={opt.joints_num} (expected {pose_dim_for(opt.joints_num)})")
        self.opt = opt
        self.vae, self.n_groups_ = build_official_vae(opt, reference_root, skeleton)
        if opt.fge:
            insert_fge(self.vae, opt)
            for m in (self.vae.motion_enc.m, self.vae.motion_dec.m):
                m.set_contact_stats(bridge.mean_t[-4:], bridge.std_t[-4:])
        if opt.cjtconv:
            insert_cjtconv(self.vae, opt, official_res_stconv(reference_root))
        self.bridge = bridge
        self._downsample = 2 ** int(opt.n_layers)                # SALAD: one temporal /2 per level

    def encode(self, motion, lengths=None):
        """Posterior mean, the latent the generators are trained on."""
        x = self.bridge.to_other(motion.float())
        mu, _ = self.vae.dist(self.vae.conv_enc(self.vae.motion_enc(x))).chunk(2, dim=-1)
        return mu

    def decode(self, latent, lengths=None):
        return self.bridge.to_ours(self.vae.decode(latent))

    def latent_shape(self, num_frames: int):
        return (temporal_latent_len(num_frames, self._downsample),
                int(self.n_groups_), int(self.opt.latent_dim))

    def forward(self, motion):
        """Training forward with a sampled posterior, on motion in the normalization of the tokenizer."""
        return self.vae(motion)


#: Component ablation (Table 5)
ABLATIONS = {
    "salad_baseline": {"fge": False, "cjtconv": False},
    "fge_only": {"fge": True, "cjtconv": False},
    "cjtconv_only": {"fge": False, "cjtconv": True},
    "fj_tok": {"fge": True, "cjtconv": True},
}


def ablation_overrides(name=None):
    """The config overrides that select a variant of ``ABLATIONS``."""
    return [f"tokenizer.{k}={v}" for k, v in ABLATIONS[name].items()] if name else []


def build(cfg, ckpt=None) -> FJTok:
    from models import flat_opt

    model = FJTok(flat_opt(cfg), cfg._roots["reference_root"], bridge_from_cfg(cfg),
                  cfg.data.get("skeleton"))
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        model.load_state_dict(load_checkpoint(path), strict=True)
    return model
