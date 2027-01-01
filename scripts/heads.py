"""Decide-style head: same layout as research/scripts/decide/model.py size c, with a variable input width."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import NONE, V

O = V + 1
NEAR = 10


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.q = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.r = nn.Parameter(torch.zeros(h, 2 * NEAR + 1))

    def forward(self, x, m, rel, p):
        B, N, d = x.shape
        q, k, v = self.q(self.n1(x)).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = self.r[:, rel][None].to(q.dtype) + m
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=a.to(q.dtype)).transpose(1, 2).reshape(B, N, d)
        x = x + F.dropout(self.o(y), p, self.training)
        return x + F.dropout(self.f(self.n2(x)), p, self.training)


class Decide(nn.Module):
    """Looks at ten sounds on either side and names which of 43 sounds was said, or none. Never sees the text."""

    def __init__(self, k=192, p=96, d=256, L=3, h=4):
        super().__init__()
        self.k = k
        self.i = nn.Linear(k, p)
        self.j = nn.Linear(10 * p + 2, d)
        self.mask = nn.Parameter(torch.zeros(d))
        self.b = nn.ModuleList(Block(d, h) for _ in range(L))
        self.n = nn.LayerNorm(d)
        self.out = nn.Linear(d, O)
        for b in self.b:
            nn.init.zeros_(b.o.weight)
            nn.init.zeros_(b.f[2].weight)

    def forward(self, x, g, n, hide=None, p=0.0):
        B, N = x.shape[:2]
        y = self.j(torch.cat([F.gelu(self.i(x)).flatten(2), g], -1))
        y = F.dropout(y, p, self.training)
        if hide is not None:
            y = torch.where(hide[..., None], self.mask.to(y.dtype), y)
        i = torch.arange(N, device=x.device)
        r = i[None] - i[:, None]
        rel = r.clamp(-NEAR, NEAR) + NEAR
        far = (r.abs() > NEAR)[None] | (i[None, None] >= n[:, None, None])
        far = far & ~torch.eye(N, dtype=torch.bool, device=x.device)[None]
        m = torch.zeros(B, 1, N, N, device=x.device).masked_fill(far[:, None], -1e4)
        for b in self.b:
            y = b(y, m, rel, p)
        return self.out(self.n(y))


def batch(items):
    N = max(len(x[0]) for x in items)
    X = np.zeros((len(items), N) + items[0][0].shape[1:], np.float32)
    G = np.zeros((len(items), N, 2), np.float32)
    for i, z in enumerate(items):
        X[i, : len(z[0])] = z[0]
        G[i, : len(z[1])] = z[1]
    return torch.from_numpy(X), torch.from_numpy(G), torch.tensor([len(z[0]) for z in items])


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
