"""第 2 步:定义 FNN(Factorization-machine supported Neural Network)模型。

    第一阶段:训练一个 FM,得到每个特征的权重 w 和向量 v
    第二阶段:特征 -> Embedding(用 FM 的 w 和 v 作为初始值)-> 多层网络 -> 分数

核心思想:Embedding 参数很多,从随机数开始学很慢。先用简单的 FM 学一个不错的起点。
这是 "预训练 + 微调" 在推荐中的早期应用。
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


class FM(nn.Module):
    """第一阶段的模型。"""

    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.linear = Linear(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)

    def forward(self, x):
        return self.linear(x) + fm_interaction(self.embedding(x))  # [B]


class FNN(nn.Module):
    """第二阶段的模型。"""

    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        # 每个特征的向量 = [FM 的权重 w, FM 的向量 v],所以长度是 1 + embed_dim
        self.embedding = FeatureEmbedding(feature_sizes, 1 + embed_dim)
        self.mlp = make_mlp(len(feature_sizes) * (1 + embed_dim))
        self.output = nn.Linear(64, 1)

    def load_from_fm(self, fm):
        """把 FM 学到的参数复制过来,作为 Embedding 的初始值。"""
        for i, table in enumerate(self.embedding.tables):
            w = fm.linear.weights[i].weight    # [取值个数, 1]
            v = fm.embedding.tables[i].weight  # [取值个数, embed_dim]
            table.weight.data = torch.cat([w, v], dim=1).detach().clone()

    def forward(self, x):
        h = self.mlp(self.embedding(x).flatten(start_dim=1))  # [B, 64]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(h).squeeze(1)  # [B]
