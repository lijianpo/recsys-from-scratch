"""第 2 步:定义 FM(Factorization Machine,因子分解机)模型。

    分数 = 线性部分(LR) + 所有特征向量的两两点积

LR 学不到特征组合。FM 给每个特征取值一个向量,用两个向量的点积表示 "这个组合有多好"。
即使某个组合从没在训练数据里出现过,也能通过向量算出分数。
"""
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


def fm_interaction(v):
    """FM 二阶交叉:所有特征向量两两做点积,再加起来。

    直接两两计算要循环很多次,用公式可以一步算完:
        两两点积之和 = 0.5 * (和的平方 - 平方的和)
    就像 a*b = 0.5 * ((a+b)^2 - (a^2 + b^2))。
    """
    square_of_sum = v.sum(dim=1) ** 2   # [B, D],D 是向量维度
    sum_of_square = (v ** 2).sum(dim=1)  # [B, D]
    return 0.5 * (square_of_sum - sum_of_square).sum(dim=1)  # [B]


class FM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.linear = Linear(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)

    def forward(self, x):
        v = self.embedding(x)  # [B, 特征数, D]
        # 一阶 + 二阶。注意这里还没有做 sigmoid,值不是概率
        return self.linear(x) + fm_interaction(v)  # [B]
