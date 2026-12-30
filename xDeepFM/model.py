"""第 2 步:定义 xDeepFM 模型。

               +-> 线性部分                    -> 分数 1 --+
    特征 ------+-> CIN(压缩交叉网络)          -> 分数 2 --+--> 相加 -> 最终分数
               +-> Deep 多层网络               -> 分数 3 --+

CIN 和 DCN 的交叉层目标相同:逐层学习更高阶的组合。
区别是 CIN 以 "整个特征向量" 为单位做交叉,而不是把向量拆成一个个数字。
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


class CIN(nn.Module):
    """压缩交叉网络:每一层都让上一层的结果,和最初的特征向量两两交叉。"""

    def __init__(self, num_features, layer_size=16, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        input_size = num_features
        for _ in range(num_layers):
            # 两两交叉得到 input_size * num_features 个向量,压缩成 layer_size 个
            self.layers.append(nn.Linear(input_size * num_features, layer_size))
            input_size = layer_size
        self.output = nn.Linear(layer_size * num_layers, 1)

    def forward(self, x0):
        # x0:[B, F, D],F 是特征数,D 是向量维度
        x = x0
        results = []
        for layer in self.layers:
            # 1. 两两交叉(对应位置相乘):[B, H, 1, D] * [B, 1, F, D] -> [B, H, F, D]
            cross = x.unsqueeze(2) * x0.unsqueeze(1)
            # 2. 把 H * F 个向量加权组合成 layer_size 个:[B, H*F, D] -> [B, layer_size, D]
            cross = cross.flatten(start_dim=1, end_dim=2)
            x = layer(cross.transpose(1, 2)).transpose(1, 2)
            # 3. 每个向量求和,变成一个数:[B, layer_size]
            results.append(x.sum(dim=2))
        return self.output(torch.cat(results, dim=1)).squeeze(1)  # [B]


def make_mlp(input_dim):
    """Deep 部分:多层全连接网络。"""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


class xDeepFM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.linear = Linear(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.cin = CIN(num_features=len(feature_sizes))
        self.mlp = make_mlp(len(feature_sizes) * embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.embedding(x)                                 # [B, F, D]
        deep = self.output(self.mlp(v.flatten(start_dim=1)))  # [B, 1]
        # 三部分相加。注意这里还没有做 sigmoid,值不是概率
        return self.linear(x) + self.cin(v) + deep.squeeze(1)  # [B]
