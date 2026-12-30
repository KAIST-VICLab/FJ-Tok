"""CJTConv -- Coupled Joint-Time Convolution, adapted from MS-G3D (Liu et al., CVPR 2020).

Eq. 4, with ``r = (kernel - 1) / 2``::

    y[t, j] = sum_{d=-r}^{r} ( W_self[d] h[t+d, j]  +  sum_{k=0}^{J-1} A[j, k] W_nbr[d] h[t+d, k] )

``A`` is the one-hop skeletal adjacency with self-loops, row-normalized and not learned. Features are
channels-first, ``[B, C, T, J]``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def adjacency_from_edges(edges) -> torch.Tensor:
    """Symmetric one-hop adjacency ``[J, J]`` with self-loops from an edge list."""
    edges = [(int(i), int(j)) for i, j in edges]
    A = torch.eye(max(max(e) for e in edges) + 1)
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return A


def group_norm(ch, groups=32):
    """GroupNorm with a group count that divides ``ch``."""
    g = min(groups, ch)
    while ch % g:
        g -= 1
    return nn.GroupNorm(g, ch, eps=1e-6)


class CJTConv(nn.Module):
    """[B, Cin, T, J] -> [B, Cout, T, J].

    Args:
        in_ch, out_ch: channel widths.
        adj: ``[J, J]`` adjacency with self-loops (row-normalized here).
        kernel: odd temporal window size.
    """

    def __init__(self, in_ch, out_ch, adj, kernel=3):
        super().__init__()
        assert kernel % 2 == 1, f"temporal kernel must be odd, got {kernel}"
        pad = ((kernel - 1) // 2, 0)                            # pad time only
        self.w_self = nn.Conv2d(in_ch, out_ch, (kernel, 1), padding=pad)
        self.w_nbr = nn.Conv2d(in_ch, out_ch, (kernel, 1), padding=pad)
        self.register_buffer("adj", adj / adj.sum(dim=-1, keepdim=True))

    def forward(self, x):
        nbr = torch.einsum("bctj, kj -> bctk", self.w_nbr(x), self.adj)
        return self.w_self(x) + nbr


class ResCJTBlock(nn.Module):
    """Residual block of two CJTConv layers, each preceded by GroupNorm and SiLU."""

    def __init__(self, ch, adj, kernel=3):
        super().__init__()
        self.norm1 = group_norm(ch)
        self.conv1 = CJTConv(ch, ch, adj, kernel)
        self.norm2 = group_norm(ch)
        self.conv2 = CJTConv(ch, ch, adj, kernel)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h
