"""第 2 步:定义 FiBiNET 模型(Feature Importance and Bilinear feature Interaction)。

                      +-> 原始向量 ---------> 双线性交叉 --+
    特征 -> Embedding-+                                    +--> 拼接 -> 多层网络 --+
                      +-> SENet 加权后的向量 -> 双线性交叉-+                       +--> 相加 -> 分数
    特征 -> 线性部分 --------------------------------------------------------------+

两个创新点:
    1. SENet:先判断每个特征有多重要,再给它的向量乘上对应的权重
    2. 双线性交叉:两个向量相乘之前,先用一个矩阵变换其中一个,比直接点积更灵活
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


def make_mlp(input_dim):
    """Deep 部分:多层全连接网络。"""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


class SENet(nn.Module):
    """给每个特征算一个重要性权重。最早来自图像领域。"""

    def __init__(self, num_fields, hidden_dim=3):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(num_fields, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, num_fields), nn.Sigmoid())

    def forward(self, v):
        z = v.mean(dim=2)           # 压缩:每个特征的向量取平均,变成一个数 [B, 特征数]
        weight = self.mlp(z)        # 激励:看过所有特征后,决定每个特征的权重 [B, 特征数]
        return v * weight.unsqueeze(2)  # 重新加权:[B, 特征数, D]


class BilinearInteraction(nn.Module):
    """双线性交叉:p_ij = (v_i W_i) * v_j,每个特征 i 有自己的矩阵 W_i。"""

    def __init__(self, num_fields, embed_dim):
        super().__init__()
        pairs = list(combinations(range(num_fields), 2))  # 两两组合,共 15 对
        self.left = [i for i, j in pairs]
        self.right = [j for i, j in pairs]
        self.weight = nn.Parameter(torch.empty(num_fields, embed_dim, embed_dim))
        nn.init.xavier_normal_(self.weight)

    def forward(self, v):
        vw = torch.einsum("bfd,fde->bfe", v, self.weight)  # 每个特征乘自己的矩阵:[B, 特征数, D]
        return vw[:, self.left] * v[:, self.right]         # [B, 15, D]


class FiBiNET(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        num_fields = len(feature_sizes)
        num_pairs = num_fields * (num_fields - 1) // 2
        self.linear = Linear(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.senet = SENet(num_fields)
        self.bilinear = BilinearInteraction(num_fields, embed_dim)
        self.senet_bilinear = BilinearInteraction(num_fields, embed_dim)
        self.mlp = make_mlp(num_pairs * embed_dim * 2)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.embedding(x)                      # [B, 特征数, D]
        p = self.bilinear(v)                       # 原始向量的交叉:[B, 15, D]
        q = self.senet_bilinear(self.senet(v))     # 加权后向量的交叉:[B, 15, D]
        h = torch.cat([p, q], dim=1).flatten(start_dim=1)  # [B, 30 * D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.linear(x) + self.output(self.mlp(h)).squeeze(1)  # [B]
