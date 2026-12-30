"""MLD (CVPR'23), transformer VAE with one latent token per clip, continuous latent 1 x 1 x 256.

The architecture is imported from https://github.com/ChenFengYe/motion-latent-diffusion under
``${reference_root}/motion-latent-diffusion``. The latent does not contain the length of the clip, so
``decode`` needs ``lengths``. MLD uses the dataset statistics, so it has no normalization bridge.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from models.tokenizers.common import MotionTokenizer, load_checkpoint, official_namespace


class MLDTokenizer(MotionTokenizer):
    is_discrete = False

    def __init__(self, opt, reference_root):
        super().__init__()
        with official_namespace(reference_root, "motion-latent-diffusion"):
            from mld.models.architectures.mld_vae import MldVae                    # official

        abl = SimpleNamespace(MLP_DIST=False, PE_TYPE="mld", SKIP_CONNECT=True, DIFF_PE_TYPE="mld")
        self.m = MldVae(ablation=abl, nfeats=int(opt.pose_dim),
                        latent_dim=[opt.latent_tokens, opt.latent_dim], ff_size=opt.ff_size,
                        num_layers=opt.num_layers, num_heads=opt.num_heads, dropout=opt.dropout,
                        arch="encoder_decoder", normalize_before=False,
                        activation=opt.activation, position_embedding="learned")
        self.opt = opt

    @torch.no_grad()
    def encode(self, motion, lengths=None):
        lengths = [motion.shape[1]] * motion.shape[0] if lengths is None else list(lengths)
        _, dist = self.m.encode(motion.float(), lengths=lengths)
        return dist.loc.permute(1, 0, 2).unsqueeze(2)                              # [B, 1, 1, 256]

    @torch.no_grad()
    def decode(self, latent, lengths):
        return self.m.decode(latent.squeeze(2).permute(1, 0, 2), lengths=list(lengths))

    def latent_shape(self, num_frames: int):
        return int(self.opt.latent_tokens), 1, int(self.opt.latent_dim)


def build(cfg, ckpt=None) -> MLDTokenizer:
    from models import flat_opt

    model = MLDTokenizer(flat_opt(cfg), cfg._roots["reference_root"])
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        full = load_checkpoint(path, key="state_dict")
        sd = {k[len("vae."):]: v for k, v in full.items() if k.startswith("vae.")}
        assert sd, f"no 'vae.*' weights found in {path}"
        model.m.load_state_dict(sd, strict=True)
    return model.freeze()
