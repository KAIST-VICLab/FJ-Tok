"""MoMask (CVPR'24), residual VQ with 6 levels, discrete latent T/4 x 1 x 512.

The architecture is imported from https://github.com/EricGuo5513/momask-codes under
``${reference_root}/MoMask``. ``encode`` returns the sum of the embeddings of all levels times
``latent_scale``. ``decode`` undoes the scaling and decodes directly, without projection to the
codebooks.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from models.tokenizers.common import (MotionTokenizer, bridge_from_cfg, load_checkpoint,
                                      official_namespace, temporal_latent_len)


class MoMaskTokenizer(MotionTokenizer):
    is_discrete = True

    def __init__(self, opt, reference_root, bridge):
        super().__init__()
        with official_namespace(reference_root, "MoMask"):
            from models.vq.model import RVQVAE                                      # official

        vq_opt = SimpleNamespace(num_quantizers=opt.num_quantizers,
                                 shared_codebook=opt.shared_codebook,
                                 quantize_dropout_prob=opt.quantize_dropout_prob, mu=0.99)
        self.m = RVQVAE(vq_opt, input_width=int(opt.pose_dim),
                        nb_code=opt.codebook_size, code_dim=opt.latent_dim,
                        output_emb_width=opt.latent_dim, down_t=2, stride_t=2, width=opt.width,
                        depth=opt.depth, dilation_growth_rate=opt.dilation_growth_rate,
                        activation=opt.activation, norm=None)
        self.opt = opt
        self.bridge = bridge
        self.latent_scale = float(opt.latent_scale)

    @torch.no_grad()
    def encode(self, motion, lengths=None):
        _, all_codes = self.m.encode(self.bridge.to_other(motion.float()))          # [nq, B, C, T']
        zq = all_codes.sum(dim=0)                                                   # [B, C, T']
        return zq.permute(0, 2, 1).unsqueeze(2) * self.latent_scale                 # [B, T', 1, C]

    @torch.no_grad()
    def decode(self, latent, lengths=None):
        zq = (latent / self.latent_scale).squeeze(2).permute(0, 2, 1)                # [B, C, T']
        return self.bridge.to_ours(self.m.decoder(zq))

    def latent_shape(self, num_frames: int):
        return (temporal_latent_len(num_frames), 1, int(self.opt.latent_dim))


def build(cfg, ckpt=None) -> MoMaskTokenizer:
    from models import flat_opt

    model = MoMaskTokenizer(flat_opt(cfg), cfg._roots["reference_root"], bridge_from_cfg(cfg))
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        # the HumanML3D release stores the weights under "net", the KIT-ML one under "vq_model"
        model.m.load_state_dict(load_checkpoint(path), strict=True)
    return model.freeze()
