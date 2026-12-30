"""FJ-Tok behind the interface of the MotionHiFlow VAE."""
from __future__ import annotations

import torch
import torch.nn as nn

from models import load_experiment
from models.tokenizers.common import build_tokenizer

#: MotionHiFlow's position code (vertical, horizontal, distance to the root) for each joint group of
#: FJ-Tok: root, left leg, right leg, spine, left arm, right arm, head. It only provides one for its own
#: six groups. Horizontal +1 is the right side, the comments in MotionHiFlow name the sides the other
#: way round.
JOINT_POS_ID = [[0, 0, 0], [-1, -1, 1], [-1, 1, 1], [1, 0, 1], [1, -1, 2], [1, 1, 2], [1, 0, 2]]


class FJTokVAE(nn.Module):
    """Takes motion in the evaluator normalization, like MotionHiFlow's VAE, and returns latents that
    are standardized with ``shift_factor`` and ``scale_factor``."""

    def __init__(self, roots, scale_factor, shift_factor):
        super().__init__()
        from src.utils.skeleton import joint_pos_id                             # official

        joint_pos_id[len(JOINT_POS_ID)] = torch.tensor(JOINT_POS_ID)
        cfg = load_experiment("configs/tokenizers/fj_tok.yaml",
                              dataset_path="configs/datasets/humanml3d.yaml", **roots)
        self.vae = build_tokenizer(cfg, random_weights=True).vae
        self.scale_factor = scale_factor
        self.shift_factor = shift_factor

    @property
    def device(self):
        return next(self.parameters()).device

    def encode(self, x):
        z, losses = self.vae.encode(x)
        return (z - self.shift_factor) * self.scale_factor, losses

    def decode(self, z):
        return self.vae.decode(z / self.scale_factor + self.shift_factor)
