"""第 2 步:定义 NFM(Neural Factorization Machine,神经因子分解机)模型。

    特征 -> Embedding -> 两两相乘再相加(得到一个向量)-> 多层网络 --+
    特征 -> 线性部分 ------------------------------------------------+--> 相加 -> 分数

和 FM 的区别:FM 把两两交叉的结果直接加成一个数;
NFM 先保留成一个向量,再送进多层网络,继续学习更复杂的组合。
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


def make_mlp(input_dim):
    """Deep 部分:多层全连接网络。"""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


def bi_interaction(v):
    """双线性交叉池化:所有特征向量两两 "对应位置相乘",再加起来,得到一个向量。

    和 FM 用的是同一个公式,只是最后没有把向量的各维加成一个数。
    """
    square_of_sum = v.sum(dim=1) ** 2    # [B, D]
    sum_of_square = (v ** 2).sum(dim=1)  # [B, D]
    return 0.5 * (square_of_sum - sum_of_square)  # [B, D]


class NFM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.linear = Linear(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.norm = nn.BatchNorm1d(embed_dim)  # 相乘后的数值很小,归一化后更容易训练
        self.mlp = make_mlp(embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.embedding(x)                    # [B, 特征数, D]
        cross = self.norm(bi_interaction(v))     # [B, D]
        deep = self.output(self.mlp(cross))      # [B, 1]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.linear(x) + deep.squeeze(1)  # [B]
