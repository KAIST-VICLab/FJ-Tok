"""SALAD (CVPR'25), continuous latent T/4 x 7 x 32.

https://github.com/seokhyeonhong/salad has no license, so none of its code is copied here. The VAE is
imported from the repository under ``${reference_root}/SALAD``. FJ-Tok is built on the same VAE.
"""
from __future__ import annotations

import copy

import torch

from models.tokenizers.common import (MotionTokenizer, bridge_from_cfg, load_checkpoint,
                                      official_namespace, temporal_latent_len)

#: the official skeleton that the hands in ``configs/datasets/motion_xpp.yaml`` are added to
_ALIAS = "t2m"


def _install_skeleton_override(skeleton):
    """Make the official code add the joints and groups of ``skeleton`` to its own skeleton ``_ALIAS``.
    Returns a function that restores the official skeleton."""
    from models.skeleton import pool as official_pool                              # official
    from models.vae import encdec as official_encdec                               # official
    from utils.skeleton import adj_list_to_edges, edges_to_adj_list                # official

    saved_adj = official_encdec.t2m_adj_list
    saved_get = official_pool.STPool._get_skeleton_pooling
    official_encdec.t2m_adj_list = edges_to_adj_list(adj_list_to_edges(saved_adj) + skeleton.edges)

    def patched(self, dataset, depth):
        body, mapping, edges = saved_get(self, dataset, depth)
        if dataset != _ALIAS:
            return body, mapping, edges
        extra = skeleton.pool_levels[depth]
        pool = torch.zeros(len(body) + len(extra.groups), max(map(max, extra.groups)) + 1)
        pool[:body.shape[0], :body.shape[1]] = body
        for i, joints in enumerate(extra.groups, len(body)):       # a group is the mean of its joints
            pool[i, joints] = 1 / len(joints)
            mapping = mapping + [[tuple(joints), i]]
        return pool, mapping, edges + extra.edges

    official_pool.STPool._get_skeleton_pooling = patched

    def restore():
        official_encdec.t2m_adj_list = saved_adj
        official_pool.STPool._get_skeleton_pooling = saved_get

    return restore


def build_official_vae(opt, reference_root, skeleton=None):
    """Return ``(official SALAD VAE, n_groups)``.

    SALAD only defines the skeletons of HumanML3D and KIT-ML and a posterior for 7 joint groups. For
    any other dataset, the joints in its config are added to the HumanML3D skeleton, and the posterior
    gets the right size.
    """
    with official_namespace(reference_root, "SALAD"):
        from models.skeleton.linear import MultiLinear                             # official
        from models.vae.model import VAE                                           # official

        restore = None
        build_opt = opt
        if opt.dataset_name not in ("t2m", "kit"):
            assert skeleton is not None, (
                f"dataset '{opt.dataset_name}' needs a `skeleton:` block in its config")
            restore = _install_skeleton_override(skeleton)
            build_opt = copy.copy(opt)
            build_opt.dataset_name = _ALIAS
        try:
            vae = VAE(build_opt)
            with torch.no_grad():
                probe = torch.zeros(1, opt.window_size, opt.joints_num, opt.latent_dim)
                n_groups = int(vae.conv_enc(probe).shape[2])
            if n_groups != vae.dist.num_experts:
                vae.dist = MultiLinear(opt.latent_dim, opt.latent_dim * 2, n_groups)
        finally:
            if restore is not None:
                restore()
    return vae, n_groups


def official_res_stconv(reference_root):
    """SALAD's residual ST-conv class."""
    with official_namespace(reference_root, "SALAD"):
        from models.skeleton.conv import ResSTConv                                 # official
    return ResSTConv


class SALADTokenizer(MotionTokenizer):
    """Official SALAD VAE, frozen, behind the common interface."""

    is_discrete = False

    def __init__(self, opt, reference_root, bridge, skeleton=None):
        super().__init__()
        self.opt = opt
        self.vae, self.n_groups_ = build_official_vae(opt, reference_root, skeleton)
        self.bridge = bridge
        self._downsample = 2 ** int(opt.n_layers)

    def encode(self, motion, lengths=None):
        x = self.bridge.to_other(motion.float())
        mu, _ = self.vae.dist(self.vae.conv_enc(self.vae.motion_enc(x))).chunk(2, dim=-1)
        return mu

    def decode(self, latent, lengths=None):
        return self.bridge.to_ours(self.vae.decode(latent))

    def latent_shape(self, num_frames: int):
        return (temporal_latent_len(num_frames, self._downsample),
                int(self.n_groups_), int(self.opt.latent_dim))


def build(cfg, ckpt=None) -> SALADTokenizer:
    from models import flat_opt

    model = SALADTokenizer(flat_opt(cfg), cfg._roots["reference_root"], bridge_from_cfg(cfg),
                           cfg.data.get("skeleton"))
    path = ckpt or cfg.tokenizer.get("checkpoint")
    if path:
        # the keys start with "vae." if the checkpoint comes from train_tokenizer.py
        state = {k.removeprefix("vae."): v for k, v in load_checkpoint(path).items()}
        model.vae.load_state_dict(state, strict=True)
    return model.freeze()
