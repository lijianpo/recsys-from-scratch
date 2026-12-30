"""粗排用低维向量和一个小网络，先快速淘汰一批候选。"""

import torch
from torch import nn

from stages.common.ranking import predict


class SmallMLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(size, 4) for size in sizes])
        self.mlp = nn.Sequential(nn.Linear(4 * len(sizes), 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        # 输入 [B, 6]，每个类别变成 4 维向量，再拼成 [B, 24]。
        vectors = [table(x[:, i]) for i, table in enumerate(self.tables)]
        return self.mlp(torch.cat(vectors, dim=1)).squeeze(1)  # [B, 1] → [B]


def score_candidates(model, data, users, candidates):
    """每个用户一行候选 [B, K]。展平后一次批量打分，再恢复列表形状。"""
    user = users[:, None].expand_as(candidates)  # [B, K]
    x = data.features(user.flatten(), candidates.flatten())  # [B × K, 6]
    return predict(model, x).reshape_as(candidates).sigmoid()  # [B, K]


def keep_top(items, scores, k):
    positions = scores.topk(k).indices  # [B, k]
    return items.gather(1, positions)  # [B, k]
