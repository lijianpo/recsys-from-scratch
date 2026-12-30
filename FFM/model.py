"""第 2 步:定义 FFM(Field-aware Factorization Machine,域感知因子分解机)模型。

    分数 = 线性部分 + 所有特征两两点积之和

和 FM 的区别:FM 中每个特征只有 1 个向量,和谁交叉都用它。
FFM 中每个特征有多个向量,和不同的 "域"(field,这里就是特征种类)交叉时用不同的向量。
例如 user_id 和 movie_id 交叉时用一个向量,和 genre 交叉时用另一个向量。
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


class FFM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=4):
        super().__init__()
        self.num_fields = len(feature_sizes)
        self.linear = Linear(feature_sizes)
        # 每个特征要存 "特征数" 个向量,参数是 FM 的很多倍,所以每个向量设得短一些
        self.embedding = FeatureEmbedding(feature_sizes, self.num_fields * embed_dim)
        # 所有的两两组合:(0,1), (0,2), ..., (4,5),6 个特征共 15 对
        pairs = list(combinations(range(self.num_fields), 2))
        self.left = [i for i, j in pairs]
        self.right = [j for i, j in pairs]

    def forward(self, x):
        # v[:, i, j] 是 "第 i 个特征和第 j 个特征交叉时" 使用的向量
        v = self.embedding(x).view(len(x), self.num_fields, self.num_fields, -1)  # [B, 6, 6, D]
        a = v[:, self.left, self.right]  # 特征 i 面对特征 j 时的向量:[B, 15, D]
        b = v[:, self.right, self.left]  # 特征 j 面对特征 i 时的向量:[B, 15, D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.linear(x) + (a * b).sum(dim=(1, 2))  # [B]
