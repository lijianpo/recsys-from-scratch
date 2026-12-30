"""第 2 步:定义 AFM(Attentional Factorization Machine,注意力因子分解机)模型。

    特征 -> Embedding -> 两两相乘(15 对)-> 注意力加权求和 --+
    特征 -> 线性部分 ----------------------------------------+--> 相加 -> 分数

和 FM 的区别:FM 认为所有交叉同等重要,直接相加。
AFM 用注意力给每一对交叉打一个权重,有用的交叉权重大,没用的权重小。
"""
from itertools import combinations

import torch
import torch.nn as nn


class Linear(nn.Module):
    """线性部分(就是 LR):每个特征取值一个权重,加起来。"""

    def __init__(self, feature_sizes):
        super().__init__()
        self.weights = nn.ModuleList([nn.Embedding(size, 1) for size in feature_sizes])
        for table in self.weights:
            nn.init.zeros_(table.weight)  # 权重从 0 开始学
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        w = torch.cat([table(x[:, i]) for i, table in enumerate(self.weights)], dim=1)
        return w.sum(dim=1) + self.bias  # [B]


class FeatureEmbedding(nn.Module):
    """每个特征一张 Embedding 表,把编号变成向量。"""

    def __init__(self, feature_sizes, embed_dim):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(size, embed_dim) for size in feature_sizes])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.01)  # 从很小的随机数开始,训练更稳定

    def forward(self, x):
        # [B, 特征数] -> [B, 特征数, embed_dim],B 是 batch 大小
        return torch.stack([table(x[:, i]) for i, table in enumerate(self.tables)], dim=1)


class AFM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, attention_dim=16):
        super().__init__()
        self.linear = Linear(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        pairs = list(combinations(range(len(feature_sizes)), 2))  # 两两组合,共 15 对
        self.left = [i for i, j in pairs]
        self.right = [j for i, j in pairs]
        # 注意力网络:输入一对特征的交叉向量,输出它的重要程度
        self.attention = nn.Sequential(nn.Linear(embed_dim, attention_dim), nn.ReLU(),
                                       nn.Linear(attention_dim, 1, bias=False))
        self.output = nn.Linear(embed_dim, 1, bias=False)

    def forward(self, x):
        v = self.embedding(x)                               # [B, 特征数, D]
        cross = v[:, self.left] * v[:, self.right]          # 每一对的交叉向量:[B, 15, D]
        weight = torch.softmax(self.attention(cross), dim=1)  # 每一对的权重:[B, 15, 1],和为 1
        pooled = (weight * cross).sum(dim=1)                # 加权求和:[B, D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.linear(x) + self.output(pooled).squeeze(1)  # [B]
