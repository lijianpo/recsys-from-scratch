"""第 2 步:定义 PNN(Product-based Neural Network,基于乘积的神经网络)模型。

                         +-> 原始向量拼接 ---------+
    特征 -> Embedding ---+-> 内积(两两点积)-----+--> 拼接 -> 多层网络 -> 分数
                         +-> 外积 -----------------+

核心思想:普通多层网络只会 "加权求和",很难学到乘法。
PNN 在 Embedding 和多层网络之间加一个 "乘积层",把乘法的结果直接算好送进去。
论文中只用内积叫 IPNN,只用外积叫 OPNN,两个都用叫 PNN*,这里实现的是 PNN*。
"""
from itertools import combinations

import torch
import torch.nn as nn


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


class PNN(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        num_fields = len(feature_sizes)
        pairs = list(combinations(range(num_fields), 2))  # 两两组合,共 15 对
        self.left = [i for i, j in pairs]
        self.right = [j for i, j in pairs]
        input_dim = num_fields * embed_dim + len(pairs) + embed_dim * embed_dim
        self.mlp = make_mlp(input_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.embedding(x)  # [B, 特征数, D]

        # 内积:每一对特征的向量做点积,得到一个数
        inner = (v[:, self.left] * v[:, self.right]).sum(dim=2)  # [B, 15]

        # 外积:两个向量的每一维两两相乘,得到 D x D 的矩阵。
        # 每一对都算太慢,论文的做法是先把所有特征向量加起来,只算一次
        total = v.sum(dim=1)                                     # [B, D]
        outer = total.unsqueeze(2) * total.unsqueeze(1)          # [B, D, D]

        h = torch.cat([v.flatten(start_dim=1), inner, outer.flatten(start_dim=1)], dim=1)
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(self.mlp(h)).squeeze(1)  # [B]
