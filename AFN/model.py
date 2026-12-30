"""第 2 步:定义 AFN(Adaptive Factorization Network,自适应因子分解网络)模型。

    特征 -> Embedding -> 取对数 -> 加权求和 -> 取指数 -> 多层网络 -> 分数
                         (这三步合起来就是任意阶的特征交叉)

核心思想:FM 固定做二阶交叉,DCN 做几阶取决于层数。AFN 让模型自己学交叉的阶数。
用到的数学技巧:exp(w1*ln(a) + w2*ln(b)) = a^w1 * b^w2
    w1=1, w2=1 -> a * b      二阶交叉
    w1=1, w2=0 -> a          只用 a
    w1=2, w2=1 -> a * a * b  三阶交叉
权重 w 是学出来的,所以 "谁和谁交叉、交叉几阶" 也是学出来的。
"""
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


class LogTransform(nn.Module):
    """对数变换层:每个神经元学习一种特征组合。"""

    def __init__(self, num_fields, num_neurons):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_neurons, num_fields))  # 每个特征的 "次数"
        nn.init.xavier_uniform_(self.weight)

    def forward(self, v):
        v = v.abs().clamp(min=1e-4)  # 对数只能作用于正数
        return torch.exp(torch.einsum("nf,bfd->bnd", self.weight, torch.log(v)))  # [B, 神经元数, D]


class AFN(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_neurons=32):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        for table in self.embedding.tables:
            # 从 1 附近开始:ln(1) = 0。如果从 0 附近开始,对数会非常大,无法训练
            nn.init.normal_(table.weight, mean=1.0, std=0.1)
        self.log_transform = LogTransform(len(feature_sizes), num_neurons)
        self.norm = nn.BatchNorm1d(num_neurons * embed_dim)
        self.mlp = make_mlp(num_neurons * embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.embedding(x)                              # [B, 特征数, D]
        cross = self.log_transform(v).flatten(start_dim=1)  # [B, 神经元数 * D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(self.mlp(self.norm(cross))).squeeze(1)  # [B]
