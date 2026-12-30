"""第 2 步:定义 DLRM(Deep Learning Recommendation Model)模型,Meta 开源的工业基线。

    数值特征 -> 底部网络 -> 向量 --+
                                   +--> 两两点积 --+
    类别特征 -> Embedding -> 向量 -+               +--> 拼接 -> 顶部网络 -> 分数
    数值特征的向量 --------------------------------+

特点:结构很简单,把数值特征也变成一个和 Embedding 一样长的向量,然后所有向量两两点积。
顶部网络只看点积的结果(和数值特征的向量),不看原始的 Embedding。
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


AGE = 2  # 年龄在输入 x 中是第几列


class DLRM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        # 年龄段有大小顺序(0 最年轻,6 最年长),正好拿来当数值特征;其余 5 个是类别特征
        self.max_age = feature_sizes[AGE] - 1
        self.category_columns = [i for i in range(len(feature_sizes)) if i != AGE]
        self.embedding = FeatureEmbedding([feature_sizes[i] for i in self.category_columns], embed_dim)
        self.bottom_mlp = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, embed_dim))

        pairs = list(combinations(range(len(feature_sizes)), 2))  # 6 个向量两两组合,共 15 对
        self.left = [i for i, j in pairs]
        self.right = [j for i, j in pairs]
        self.top_mlp = make_mlp(len(pairs) + embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        # 1. 数值特征缩放到 0~1,经过底部网络变成向量
        age = x[:, AGE:AGE + 1].float() / self.max_age             # [B, 1]
        dense = self.bottom_mlp(age)                               # [B, D]

        # 2. 类别特征查 Embedding 表,和数值特征的向量放在一起
        v = self.embedding(x[:, self.category_columns])            # [B, 5, D]
        v = torch.cat([dense.unsqueeze(1), v], dim=1)              # [B, 6, D]

        # 3. 两两点积,再送进顶部网络。注意这里还没有做 sigmoid,值不是概率
        dots = (v[:, self.left] * v[:, self.right]).sum(dim=2)     # [B, 15]
        return self.output(self.top_mlp(torch.cat([dots, dense], dim=1))).squeeze(1)  # [B]
