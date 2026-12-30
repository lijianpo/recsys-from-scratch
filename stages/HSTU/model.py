"""单头 HSTU。用逐点 SiLU 聚合历史，再用门控决定保留哪些信息。"""

import torch
from torch import nn
from torch.nn import functional as F


class HSTUBlock(nn.Module):
    def __init__(self, dim, length):
        super().__init__()
        self.input_norm = nn.LayerNorm(dim)
        self.project = nn.Linear(dim, 4 * dim)
        self.relative_bias = nn.Embedding(length, 1)
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, dim)

    def forward(self, x, valid):
        # 一次投影得到门、值、查询、键。每个张量为 [B, L, D]。
        hidden = F.silu(self.project(self.input_norm(x)))  # [B, L, 4D]
        gate, value, query, key = hidden.chunk(4, dim=-1)

        # 第 i 行只能读到前 i 个位置及自己。填充列不能参与聚合。
        position = torch.arange(x.size(1), device=x.device)  # [L]
        distance = position[:, None] - position[None, :]  # [L, L]
        bias = self.relative_bias(distance.clamp(min=0)).squeeze(-1)  # [L, L]
        allowed = (distance >= 0) & valid[:, None, :]  # [B, L, L]
        score = query @ key.transpose(1, 2) + bias  # [B, L, L]
        weights = F.silu(score).masked_fill(~allowed, 0)  # [B, L, L]
        pooled = weights @ value  # [B, L, D]
        update = self.output(self.norm(pooled) * gate)
        return (x + update) * valid.unsqueeze(-1)


class HSTU(nn.Module):
    def __init__(self, n_movies, length=20, dim=32):
        super().__init__()
        self.items = nn.Embedding(n_movies + 1, dim, padding_idx=0)
        self.blocks = nn.ModuleList([HSTUBlock(dim, length) for _ in range(2)])
        self.readout = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_movies))

    def forward(self, history):
        x = self.items(history + 1)  # [B, L, D]，-1 填充平移到 0
        for block in self.blocks:
            x = block(x, history >= 0)
        # 左侧补齐，最后一个位置对应最近一次喜欢。
        return self.readout(x[:, -1])  # [B, D] → [B, 电影数]
