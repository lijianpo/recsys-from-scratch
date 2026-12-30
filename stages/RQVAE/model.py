"""第一个码本编码向量，后面的码本逐层编码还没解释的残差。"""

from collections import Counter

import torch
from torch import nn

from stages.VQVAE.model import Codebook


class ResidualQuantizer(nn.Module):
    def __init__(self, depth=3, size=32):
        super().__init__()
        self.books = nn.ModuleList([Codebook(size) for _ in range(depth)])

    @torch.no_grad()
    def initialize(self, residual):
        for book in self.books:
            book.initialize(residual)
            nearest, _, _ = book(residual)  # [B, 16]
            residual = residual - nearest

    def forward(self, z):
        residual = z  # [B, 16]
        quantized = torch.zeros_like(z)
        penalty = 0
        codes = []
        for book in self.books:
            nearest, code, loss = book(residual)  # [B, 16]，[B, 1]，标量
            codes.append(code)
            quantized = quantized + nearest
            residual = residual - nearest.detach()
            penalty = penalty + loss
        return quantized, torch.cat(codes, dim=1), penalty  # [B, 16]，[B, 层数]，标量


def unique_ids(codes):
    """相同三段编码下，按电影目录的固定顺序追加 0、1、2… 作为区分码。"""
    count = Counter()
    suffix = []
    for row in codes.tolist():
        key = tuple(row)
        suffix.append(count[key])
        count[key] += 1
    return torch.cat([codes, torch.tensor(suffix)[:, None]], dim=1)  # [电影数, 3] → [电影数, 4]
