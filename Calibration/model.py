"""第 2 步:定义 DeepFM 模型(和 DeepFM 目录中的完全相同)。

这个项目的重点是校准,见 calibrate.py。

               +-> 线性部分       -> 一阶分数 --+
    特征 ------+-> FM 两两点积    -> 二阶分数 --+--> 相加 -> 最终分数
               +-> Deep 多层网络  -> 高阶分数 --+

和 Wide & Deep 的区别:用 FM 代替 Wide,不需要人工设计交叉特征。
FM 和 Deep 共用同一套 Embedding,一起训练。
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


def make_mlp(input_dim):
    """Deep 部分:多层全连接网络。"""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


class DeepFM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.linear = Linear(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.mlp = make_mlp(len(feature_sizes) * embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.embedding(x)                                      # [B, 特征数, D]
        deep = self.output(self.mlp(v.flatten(start_dim=1)))       # [B, 1]
        # 三部分相加。注意这里还没有做 sigmoid,值不是概率
        return self.linear(x) + fm_interaction(v) + deep.squeeze(1)  # [B]
