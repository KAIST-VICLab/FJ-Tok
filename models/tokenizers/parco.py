"""ParCo (ECCV'24), one VQ-VAE per body part, discrete latent T/4 x 6 x 128.

The architecture is imported from https://github.com/qrzou/ParCo under ``${reference_root}/ParCo``.
``encode`` returns the codebook embeddings of the six parts times ``latent_scale``, which has one value
per part. The 64-dimensional codes of the root part are zero-padded to 128. ``decode`` undoes the
scaling and decodes directly, without projection to the codebooks.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from models.tokenizers.common import (MotionTokenizer, bridge_from_cfg, load_checkpoint,
                                      official_namespace, temporal_latent_len)

PARTS = ("Root", "R_Leg", "L_Leg", "Backbone", "R_Arm", "L_Arm")


class ParCoTokenizer(MotionTokenizer):
    is_discrete = True
    scale_groups = ((0,), (1,), (2,), (3,), (4,), (5,))

    def __init__(self, opt, reference_root, bridge, train_config):
        super().__init__()
        with official_namespace(reference_root, "ParCo"):
            import models.vqvae_bodypart as parco_vqvae                            # official
            from dataset.dataset_VQ_bodypart import parts2whole, whole2parts        # official

        self._whole2parts, self._parts2whole = whole2parts, parts2whole
        self._mode = opt.dataset_name                       # "t2m" | "kit", for the official split
        with open(train_config, encoding="utf-8") as f:
            tc = json.load(f)
        arch = tc["vqvae_arch_cfg"]
        self.part_dims = tuple(int(arch["parts_code_dim"][p]) for p in PARTS)

        class _Args(dict):                                  # dict + attribute access, as EasyDict
            __getattr__ = dict.__getitem__

        self.m = parco_vqvae.HumanVQVAEBodyPart(
            _Args(tc), arch["parts_code_nb"], arch["parts_code_dim"], arch["parts_output_dim"],
            arch["parts_hidden_dim"], tc["down_t"], tc["stride_t"], tc["depth"],
            tc["dilation_growth_rate"], tc["vq_act"], tc["vq_norm"])
        self.opt = opt
        self.bridge = bridge
        self.width = max(self.part_dims)
        self.register_buffer("scale", torch.tensor(opt.latent_scale).view(1, 1, 6, 1))

    @torch.no_grad()
    def encode(self, motion, lengths=None):
        xe = self.bridge.to_other(motion.float())
        # the official whole2parts is unbatched numpy
        per_b = [self._whole2parts(xe[b].cpu().numpy(), mode=self._mode) for b in range(xe.shape[0])]
        parts = [torch.stack([pb[i] for pb in per_b]).float().to(xe.device) for i in range(6)]
        codes = self.m.encode(parts)                                                # 6 x [B, T']
        toks = []
        for i, name in enumerate(PARTS):
            zq = getattr(self.m.vqvae, f"quantizer_{name}").dequantize(codes[i])    # [B, T', d_i]
            toks.append(F.pad(zq, (0, self.width - zq.shape[-1])))
        return torch.stack(toks, dim=2) * self.scale                                # [B, T', 6, 128]

    @torch.no_grad()
    def decode(self, latent, lengths=None):
        z = latent / self.scale
        parts_out = []
        for i, name in enumerate(PARTS):
            zq = z[:, :, i, :self.part_dims[i]].permute(0, 2, 1).contiguous()
            xd = getattr(self.m.vqvae, f"dec_{name}")(zq)
            parts_out.append(self.m.vqvae.postprocess(xd))
        out = self._parts2whole(parts_out, mode=self._mode, shared_joint_rec_mode="Avg")
        return self.bridge.to_ours(out)

    def latent_shape(self, num_frames: int):
        return temporal_latent_len(num_frames), 6, self.width


def build(cfg, ckpt=None) -> ParCoTokenizer:
    from models import flat_opt

    model = ParCoTokenizer(flat_opt(cfg), cfg._roots["reference_root"], bridge_from_cfg(cfg),
                           cfg.tokenizer.source_train_config)
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        model.m.load_state_dict(load_checkpoint(path, key="net"), strict=True)
    return model.freeze()
