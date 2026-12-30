"""第 2 步:定义 EDCN(Enhanced Deep & Cross Network)模型。

                     +-> 门控 -> 交叉层 --+            +-> 门控 -> 交叉层 --+
    特征 -> Embedding+                    +--> 桥接 ---+                    +--> 桥接 -> ... -> 分数
                     +-> 门控 -> 全连接层-+            +-> 门控 -> 全连接层-+

DCN 的问题:交叉网络和深度网络各算各的,到最后一步才合并,中间没有交流。
EDCN 加了两个小模块:
    1. 桥接(bridge):每一层结束后,把两边的结果逐位相乘,让它们交换信息
    2. 调节(regulation):用门控给两个网络分配不同的特征,让它们各有侧重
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
    """DCN 的交叉层:新的 x = x0 * (x · w) + b + x"""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Linear(dim, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x0, x):
        return x0 * self.weight(x) + self.bias + x  # [B, dim]


class Regulation(nn.Module):
    """调节模块:每个特征一个可学习的权重,两个网络各用一套。"""

    def __init__(self, num_fields):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(num_fields))  # 从 0 开始,即所有特征权重相同

    def forward(self, x):
        num_fields = len(self.gate)
        weight = torch.softmax(self.gate, dim=0) * num_fields  # 平均值为 1:[特征数]
        x = x.view(len(x), num_fields, -1)                     # 拆回每个特征:[B, 特征数, D]
        return (x * weight.view(1, -1, 1)).flatten(start_dim=1)  # [B, dim]


class EDCN(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_layers=3):
        super().__init__()
        num_fields = len(feature_sizes)
        dim = num_fields * embed_dim
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.cross_gates = nn.ModuleList([Regulation(num_fields) for _ in range(num_layers)])
        self.deep_gates = nn.ModuleList([Regulation(num_fields) for _ in range(num_layers)])
        self.cross_layers = nn.ModuleList([CrossLayer(dim) for _ in range(num_layers)])
        # 桥接要求两边一样长,所以全连接层的宽度也是 dim
        self.deep_layers = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU())
             for _ in range(num_layers)])
        self.output = nn.Linear(dim * 3, 1)

    def forward(self, x):
        bridge = self.embedding(x).flatten(start_dim=1)  # [B, dim]
        x0 = self.cross_gates[0](bridge)
        layers = zip(self.cross_gates, self.deep_gates, self.cross_layers, self.deep_layers)
        for cross_gate, deep_gate, cross_layer, deep_layer in layers:
            cross = cross_layer(x0, cross_gate(bridge))  # 交叉网络走一层:[B, dim]
            deep = deep_layer(deep_gate(bridge))         # 深度网络走一层:[B, dim]
            bridge = cross * deep                        # 桥接,作为两边下一层的输入:[B, dim]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(torch.cat([cross, deep, bridge], dim=1)).squeeze(1)  # [B]
