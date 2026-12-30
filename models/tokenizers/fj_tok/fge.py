"""FGE -- Feature-Group Embedding.

Layout of the pose vector (Eq. 1). HumanML3D, KIT-ML and Motion-X++ only differ in J::

    root     4              root velocities and height
    ric      3 * (J - 1)    joint positions, joints 1..J-1
    rot      6 * (J - 1)    continuous 6D rotations, joints 1..J-1
    vel      3 * J          joint velocities, joints 0..J-1
    contact  4              binary foot-contact states

    FGE      : [B, T, D]     -> [B, ch, T, J]
    FGEHead  : [B, ch, T, J] -> [B, T, D]

Pose vectors are normalized, foot-contact states are not: both modules hold the mean and standard
deviation of the contact channels to convert between the two.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIM, RIC_DIM, ROT_DIM, VEL_DIM, CONTACT_DIM = 4, 3, 6, 3, 4


def feature_slices(joints_num: int) -> dict:
    """Start/stop index of each feature group in the flat pose vector, and its width ``pose_dim``."""
    j = joints_num
    widths = [ROOT_DIM, RIC_DIM * (j - 1), ROT_DIM * (j - 1), VEL_DIM * j, CONTACT_DIM]
    names = ["root", "ric", "rot", "vel", "contact"]
    out, off = {}, 0
    for name, w in zip(names, widths):
        out[name] = (off, off + w)
        off += w
    out["pose_dim"] = off
    return out


def pose_dim_for(joints_num: int) -> int:
    return feature_slices(joints_num)["pose_dim"]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    """``W_out(SiLU(a) * b)`` with ``(a, b) = W_in x``. ``W_out`` starts at zero."""

    def __init__(self, dim):
        super().__init__()
        self.w_in = nn.Linear(dim, 2 * dim, bias=False)
        self.w_out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.w_out.weight)

    def forward(self, x):
        a, b = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(F.silu(a) * b)


class JointWiseProjection(nn.Module):
    """A separate linear layer for each joint, starting at zero."""

    def __init__(self, joints_num, ch):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(joints_num, ch, ch))
        self.bias = nn.Parameter(torch.zeros(joints_num, ch))

    def forward(self, x):                                       # [B, T, J, ch]
        return torch.einsum("btjc, jcd -> btjd", x, self.weight) + self.bias


class JointWiseRefinement(nn.Module):
    """One refinement layer: SwiGLU feature fusion and joint-wise projection, both residual. The
    decoder applies them in reverse order (``mirror``)."""

    def __init__(self, joints_num, ch, mirror=False):
        super().__init__()
        self.fusion_norm = RMSNorm(ch)
        self.fusion = SwiGLU(ch)
        self.joint_norm = RMSNorm(ch)
        self.joint_proj = JointWiseProjection(joints_num, ch)
        self.mirror = mirror

    def forward(self, h):                                       # [B, T, J, ch]
        if self.mirror:
            h = h + self.joint_proj(self.joint_norm(h))
            return h + self.fusion(self.fusion_norm(h))
        h = h + self.fusion(self.fusion_norm(h))
        return h + self.joint_proj(self.joint_norm(h))


class _PoseLayout(nn.Module):
    """Skeleton and contact statistics shared by ``FGE`` and ``FGEHead``."""

    def __init__(self, ch, joints_num, contact_joints):
        super().__init__()
        self.J = int(joints_num)
        self.ch = int(ch)
        self.contact_joints = [int(c) for c in contact_joints]
        assert len(set(self.contact_joints)) == CONTACT_DIM and max(self.contact_joints) < self.J, (
            f"expected {CONTACT_DIM} different contact joints below {self.J}, got {contact_joints}")
        self.slices = feature_slices(self.J)
        self.pose_dim = self.slices["pose_dim"]
        self.register_buffer("contact_mean", torch.zeros(CONTACT_DIM))
        self.register_buffer("contact_std", torch.ones(CONTACT_DIM))

    def set_contact_stats(self, mean, std):
        """Mean and std of the contact channels in the normalization of the pose vectors."""
        self.contact_mean.copy_(mean)
        self.contact_std.copy_(std)


class FGE(_PoseLayout):
    """Feature-group projections shared by all joints, followed by joint-wise refinement.

    Args:
        ch: embedding width (= tokenizer ``latent_dim``).
        joints_num: J.
        contact_joints: the joint of each of the 4 contact channels, pi(k) in the paper.
        refine_layers: number of joint-wise refinement layers.
    """

    def __init__(self, ch, joints_num, contact_joints, refine_layers=1):
        super().__init__(ch, joints_num, contact_joints)
        self.phi_root = nn.Linear(ROOT_DIM, ch)
        self.phi_ric = nn.Linear(RIC_DIM, ch)
        self.phi_rot = nn.Linear(ROT_DIM, ch)
        self.phi_vel = nn.Linear(VEL_DIM + 1, ch)               # velocity and contact indicator
        self.norm_root, self.norm_ric = RMSNorm(ch), RMSNorm(ch)
        self.norm_rot, self.norm_vel = RMSNorm(ch), RMSNorm(ch)
        self.refine = nn.ModuleList(JointWiseRefinement(self.J, ch) for _ in range(refine_layers))

    def contact_indicator(self, contact):
        """Eq. 2: ``q[:, :, contact_joints[k]] = contact[:, :, k]``, 0 for all other joints."""
        B, T, _ = contact.shape
        q = contact.new_zeros(B, T, self.J)
        q[:, :, self.contact_joints] = contact
        return q

    def forward(self, x):
        assert x.dim() == 3 and x.shape[-1] == self.pose_dim, (
            f"FGE expects [B, T, {self.pose_dim}] for J={self.J}, got {tuple(x.shape)}")
        B, T, _ = x.shape
        J, s = self.J, self.slices
        root = x[..., s["root"][0]:s["root"][1]]
        ric = x[..., s["ric"][0]:s["ric"][1]].reshape(B, T, J - 1, RIC_DIM)
        rot = x[..., s["rot"][0]:s["rot"][1]].reshape(B, T, J - 1, ROT_DIM)
        vel = x[..., s["vel"][0]:s["vel"][1]].reshape(B, T, J, VEL_DIM)
        contact = x[..., s["contact"][0]:s["contact"][1]] * self.contact_std + self.contact_mean

        # contact-augmented velocity [X_vel_j ; q_j]
        vel = torch.cat([vel, self.contact_indicator(contact).unsqueeze(-1)], dim=-1)

        h_root = self.norm_root(self.phi_root(root))            # [B, T, ch]
        h_ric = self.norm_ric(self.phi_ric(ric))                # [B, T, J-1, ch]
        h_rot = self.norm_rot(self.phi_rot(rot))                # [B, T, J-1, ch]
        h_vel = self.norm_vel(self.phi_vel(vel))                # [B, T, J, ch]

        # Eq. 3: feature-group stem
        s0 = h_root + h_vel[:, :, 0]                            # s_0
        sj = h_ric + h_rot + h_vel[:, :, 1:]                    # s_j, 1 <= j < J
        h = torch.cat([s0.unsqueeze(2), sj], dim=2)             # [B, T, J, ch]

        for layer in self.refine:
            h = layer(h)
        return h.permute(0, 3, 1, 2)                            # [B, ch, T, J]


class FGEHead(_PoseLayout):
    """Mirror of ``FGE`` with one readout per feature group and a sigmoid for the contact states."""

    def __init__(self, ch, joints_num, contact_joints, refine_layers=1):
        super().__init__(ch, joints_num, contact_joints)
        self.refine = nn.ModuleList(JointWiseRefinement(self.J, ch, mirror=True)
                                    for _ in range(refine_layers))
        self.out_root = nn.Linear(ch, ROOT_DIM)
        self.out_ric = nn.Linear(ch, RIC_DIM)
        self.out_rot = nn.Linear(ch, ROT_DIM)
        self.out_vel = nn.Linear(ch, VEL_DIM)
        self.out_contact = nn.Linear(ch, 1)

    def forward(self, h):
        assert h.dim() == 4 and h.shape[1] == self.ch and h.shape[3] == self.J, (
            f"FGEHead expects [B, {self.ch}, T, {self.J}], got {tuple(h.shape)}")
        h = h.permute(0, 2, 3, 1)                               # [B, T, J, ch]
        for layer in self.refine:
            h = layer(h)
        root = self.out_root(h[:, :, 0])
        ric = self.out_ric(h[:, :, 1:]).flatten(2)
        rot = self.out_rot(h[:, :, 1:]).flatten(2)
        vel = self.out_vel(h).flatten(2)
        contact = torch.sigmoid(self.out_contact(h[:, :, self.contact_joints])).flatten(2)
        contact = (contact - self.contact_mean) / self.contact_std
        return torch.cat([root, ric, rot, vel, contact], dim=-1)
