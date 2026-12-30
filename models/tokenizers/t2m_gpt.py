"""T2M-GPT (CVPR'23), VQ-VAE with one codebook, discrete latent T/4 x 1 x 512.

The architecture is imported from https://github.com/Mael-zys/T2M-GPT under
``${reference_root}/T2M-GPT``. ``encode`` returns the codebook embeddings times ``latent_scale``.
``decode`` undoes the scaling and decodes directly, without projection to the codebook.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from models.tokenizers.common import (MotionTokenizer, bridge_from_cfg, load_checkpoint,
                                      official_namespace, temporal_latent_len)


class T2MGPTTokenizer(MotionTokenizer):
    is_discrete = True

    def __init__(self, opt, reference_root, bridge):
        super().__init__()
        conv = dict(down_t=2, stride_t=2, width=opt.width, depth=opt.depth,
                    dilation_growth_rate=opt.dilation_growth_rate, activation=opt.activation,
                    norm=None)
        with official_namespace(reference_root, "T2M-GPT"):
            from models.encdec import Decoder, Encoder                              # official
            from models.vqvae import HumanVQVAE                                     # official

            args = SimpleNamespace(quantizer="reset", mu=0.99, dataname=opt.dataset_name)
            self.m = HumanVQVAE(args, nb_code=opt.codebook_size, code_dim=opt.latent_dim,
                                output_emb_width=opt.latent_dim, **conv)
            if opt.pose_dim not in (251, 263):       # the only widths that HumanVQVAE provides
                self.m.vqvae.encoder = Encoder(opt.pose_dim, opt.latent_dim, **conv)
                self.m.vqvae.decoder = Decoder(opt.pose_dim, opt.latent_dim, **conv)
        self.opt = opt
        self.bridge = bridge
        self.latent_scale = float(opt.latent_scale)

    @torch.no_grad()
    def encode(self, motion, lengths=None):
        idx = self.m.encode(self.bridge.to_other(motion.float()))                  # [B, T']
        zq = self.m.vqvae.quantizer.dequantize(idx)                                # [B, T', C]
        return zq.unsqueeze(2) * self.latent_scale

    @torch.no_grad()
    def decode(self, latent, lengths=None):
        zq = (latent / self.latent_scale).squeeze(2)                               # [B, T', C]
        out = self.m.vqvae.postprocess(self.m.vqvae.decoder(zq.permute(0, 2, 1).contiguous()))
        return self.bridge.to_ours(out)

    def latent_shape(self, num_frames: int):
        return (temporal_latent_len(num_frames), 1, int(self.opt.latent_dim))


def build(cfg, ckpt=None) -> T2MGPTTokenizer:
    from models import flat_opt

    model = T2MGPTTokenizer(flat_opt(cfg), cfg._roots["reference_root"], bridge_from_cfg(cfg))
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        model.m.load_state_dict(load_checkpoint(path, key="net"), strict=True)
    return model.freeze()
