"""第 2 步:定义 DCN(Deep & Cross Network)模型。

                         +-> Cross 交叉层 x 3 --+
    特征 -> Embedding ---+                      +--> 拼接 -> 分数
                         +-> Deep 多层网络 -----+

FM 只能学两个特征的组合(二阶)。DCN 每多一层交叉层,就能多学一阶:
3 层交叉层最高可以学到 4 个特征的组合。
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


class CrossLayer(nn.Module):
    """交叉层:新的 x = x0 * (x 和 w 的点积) + b + x

    x0 是最初的输入。每一层都让当前的 x 再和 x0 交叉一次。
    """

    def __init__(self, dim):
        super().__init__()
        self.w = nn.Linear(dim, 1, bias=False)     # 权重是一个向量
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, x0, x):
        return x0 * self.w(x) + self.b + x  # [B, dim] * [B, 1] -> [B, dim]


def make_mlp(input_dim):
    """Deep 部分:多层全连接网络。"""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


class DCN(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_cross_layers=3):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        input_dim = len(feature_sizes) * embed_dim
        self.cross_layers = nn.ModuleList(
            [CrossLayer(input_dim) for _ in range(num_cross_layers)])
        self.mlp = make_mlp(input_dim)
        self.output = nn.Linear(input_dim + 64, 1)

    def forward(self, x):
        x0 = self.embedding(x).flatten(start_dim=1)  # 所有特征向量拼接:[B, input_dim]

        # Cross 部分:每过一层,交叉的阶数加 1
        cross = x0
        for layer in self.cross_layers:
            cross = layer(x0, cross)                 # [B, input_dim]

        # Deep 部分
        deep = self.mlp(x0)                          # [B, 64]

        # 拼接后输出分数 [B]。注意这里还没有做 sigmoid,值不是概率
        return self.output(torch.cat([cross, deep], dim=1)).squeeze(1)
