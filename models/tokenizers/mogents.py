"""MoGenTS (NeurIPS'24), 2D joint-time residual VQ, discrete latent T/4 x 7 x 1024.

The architecture is imported from https://github.com/weihaosky/mogents under
``${reference_root}/mogents``. It has two streams with 6 residual levels each:

    1D  temporal stream over the whole pose vector, 512 codes x 512 dim      -> token 0, zero-padded
    2D  joint-time stream over a map of 12 channels per joint, 256 x 1024    -> tokens 1..6

``encode`` returns the sum of the embeddings of all levels, times one ``latent_scale`` per stream.
``decode`` undoes the scaling and decodes directly, without projection to the codebooks. They follow
``RVQVAE.encode`` and ``RVQVAE.forward_decoder`` of that repository (MIT License), with embeddings in
place of codebook indices. The 2D stream is defined for 22 and 21 joints only.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models.tokenizers.common import (MotionTokenizer, bridge_from_cfg, load_checkpoint,
                                      official_namespace, temporal_latent_len)


class MoGenTSTokenizer(MotionTokenizer):
    is_discrete = True
    scale_groups = ((0,), (1, 2, 3, 4, 5, 6))

    def __init__(self, opt, reference_root, bridge):
        super().__init__()
        with official_namespace(reference_root, "mogents"):
            from models.vq.model import RVQVAE                                      # official

        vq_args = SimpleNamespace(
            dataset_name="kit" if opt.dataset_name == "kit" else "humanml3d",
            num_quantizers=opt.num_quantizers, shared_codebook=opt.shared_codebook,
            quantize_dropout_prob=opt.quantize_dropout_prob, mu=0.99,
            nb_code1d=opt.codebook_size_1d, code_dim1d=opt.latent_dim_1d,
            nb_code2d=opt.codebook_size_2d, code_dim2d=opt.latent_dim_2d)
        # the official quantizer calls .cuda() in its constructor, which would fail without a GPU
        _cuda = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *a, **k: self
        try:
            self.m = RVQVAE(vq_args, input_width=int(opt.pose_dim), down_t=2, stride_t=2,
                            width=opt.width, depth=opt.depth,
                            dilation_growth_rate=opt.dilation_growth_rate,
                            activation=opt.activation, norm=None)
        finally:
            torch.Tensor.cuda = _cuda
        self.opt = opt
        self.bridge = bridge
        self.width = int(opt.latent_dim_2d)
        self.scale_1d = float(opt.latent_scale_1d)
        self.scale_2d = float(opt.latent_scale_2d)

    def _to_joint_map(self, xe):
        """[B, T, D] -> per-joint map [B, T, J0, 12]: RIC at 0:3, 6D rotation at 3:9 and velocity at
        9:12. Joint 0 only has a velocity."""
        B, T, _ = xe.shape
        J0 = self.m.J0
        x2d = xe.new_zeros(B, T, J0, 12)
        x2d[:, :, 1:, 0:3] = xe[:, :, 4:4 + (J0 - 1) * 3].reshape(B, T, J0 - 1, 3)
        x2d[:, :, 1:, 3:9] = xe[:, :, 4 + (J0 - 1) * 3:4 + (J0 - 1) * 9].reshape(B, T, J0 - 1, 6)
        x2d[:, :, :, 9:12] = xe[:, :, 4 + (J0 - 1) * 9:4 + (J0 - 1) * 9 + J0 * 3] \
            .reshape(B, T, J0, 3)
        return x2d

    @torch.no_grad()
    def encode(self, motion, lengths=None):
        from einops import rearrange

        xe = self.bridge.to_other(motion.float())
        B = xe.shape[0]
        _, codes1d = self.m.quantizer1d.quantize(self.m.encoder1d(self.m.preprocess(xe)),
                                                 return_latent=True)
        z1d = codes1d.sum(0).permute(0, 2, 1)                              # [B, T', 512]
        jpad = (0, 0, 1, 1) if self.m.J0 == 22 else (0, 0, 1, 2)
        x2d = F.pad(self._to_joint_map(xe), jpad)
        h2d = self.m.encoder2d(rearrange(x2d, "b t j d -> b d t j"))
        _, codes2d = self.m.quantizer2d.quantize(rearrange(h2d, "b d t j -> (b j) d t"),
                                                 return_latent=True)
        z2d = codes2d.sum(0).reshape(B, self.m.J, self.width, -1).permute(0, 3, 1, 2)
        tok0 = F.pad(z1d, (0, self.width - z1d.shape[-1]))
        return torch.cat([tok0.unsqueeze(2) * self.scale_1d, z2d * self.scale_2d], dim=2)

    @torch.no_grad()
    def decode(self, latent, lengths=None):
        from einops import rearrange

        B, T, _, _ = latent.shape
        J, D = self.m.J, self.width
        z1d = (latent[:, :, 0, :self.opt.latent_dim_1d] / self.scale_1d).permute(0, 2, 1)
        x_out1d = self.m.decoder1d(z1d)
        z2d = latent[:, :, 1:, :] / self.scale_2d
        x2d = rearrange(z2d, "b t j d -> b (j d) t")
        x2d_q = self.m.linear_merge(x2d.permute(0, 2, 1).reshape(B * T, J * D)) \
            .reshape(B, T, J * D).permute(0, 2, 1)
        x2d_out = self.m.decoder2d(rearrange(x2d_q.reshape(B, J, D, T), "b j d t -> b d t j"))
        T0 = x2d_out.shape[1]
        J0, pdim = self.m.J0, int(self.opt.pose_dim)
        sl = slice(1, -1) if J0 == 22 else slice(1, -2)
        x2d_out = x2d_out.reshape(B, T0, 24, 12)[:, :, sl, :].reshape(B * T0, J0, 12)
        jm = latent.new_zeros(B, T0, pdim)
        jm[:, :, :4] = x2d_out[:, 0, :4].reshape(B, T0, -1)
        jm[:, :, -4:] = x2d_out[:, 0, 4:8].reshape(B, T0, -1)
        jm[:, :, 4:4 + (J0 - 1) * 3] = x2d_out[:, 1:, :3].reshape(B, T0, -1)
        jm[:, :, 4 + (J0 - 1) * 3:4 + (J0 - 1) * 9] = x2d_out[:, 1:, 3:9].reshape(B, T0, -1)
        jm[:, :, 4 + (J0 - 1) * 9:4 + (J0 - 1) * 9 + J0 * 3] = x2d_out[:, :, 9:12].reshape(B, T0, -1)
        return self.bridge.to_ours(self.m.linear_out(torch.cat([x_out1d, jm], dim=2)))

    def latent_shape(self, num_frames: int):
        return temporal_latent_len(num_frames), 7, self.width


def build(cfg, ckpt=None) -> MoGenTSTokenizer:
    from models import flat_opt

    model = MoGenTSTokenizer(flat_opt(cfg), cfg._roots["reference_root"], bridge_from_cfg(cfg))
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        model.m.load_state_dict(load_checkpoint(path, key="vq_model"), strict=True)
    return model.freeze()
