"""第 2 步:定义 GDCN(Gated Deep & Cross Network,门控深度交叉网络)模型。

                         +-> 门控交叉层 x 3 --+
    特征 -> Embedding ---+                    +--> 拼接 -> 分数
                         +-> Deep 多层网络 ---+

和 DCN-V2 的唯一区别:交叉层多了一个门控。
DCN-V2 每一层把所有交叉都保留下来,层数一多就混进很多噪声;
GDCN 用 0~1 的门控筛一遍,只留下有用的交叉。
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


class GatedCrossLayer(nn.Module):
    """门控交叉层:新的 x = x0 * (W x + b) * 门控 + x

    去掉 "* 门控" 就是 DCN-V2 的交叉层。
    """

    def __init__(self, dim):
        super().__init__()
        self.cross = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, dim)

    def forward(self, x0, x):
        gate = torch.sigmoid(self.gate(x))    # 每一维一个 0~1 的数:[B, dim]
        return x0 * self.cross(x) * gate + x  # [B, dim]


def make_mlp(input_dim):
    """Deep 部分:多层全连接网络。"""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


class GDCN(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_cross_layers=3):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        input_dim = len(feature_sizes) * embed_dim
        self.cross_layers = nn.ModuleList(
            [GatedCrossLayer(input_dim) for _ in range(num_cross_layers)])
        self.mlp = make_mlp(input_dim)
        self.output = nn.Linear(input_dim + 64, 1)

    def forward(self, x):
        x0 = self.embedding(x).flatten(start_dim=1)  # 所有特征向量拼接:[B, input_dim]
        cross = x0
        for layer in self.cross_layers:
            cross = layer(x0, cross)                 # [B, input_dim]
        deep = self.mlp(x0)                          # [B, 64]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(torch.cat([cross, deep], dim=1)).squeeze(1)  # [B]
