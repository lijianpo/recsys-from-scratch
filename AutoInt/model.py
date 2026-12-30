"""第 2 步:定义 AutoInt 模型。

    特征 -> Embedding -> 自注意力层 x 2 -> 拼接 -> 分数

把每个特征看成句子里的一个词,用自注意力(Transformer 的核心)让特征互相 "看":
每个特征都会找出和自己相关的其他特征,把它们的信息融合进来,这就是自动特征交叉。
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


class InteractingLayer(nn.Module):
    """自注意力层:每个特征根据相关程度,融合其他特征的信息。"""

    def __init__(self, dim, num_heads=2):
        super().__init__()
        # 多头注意力:每个头关注一种关系
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.residual = nn.Linear(dim, dim)

    def forward(self, v):
        # 自注意力:query、key、value 都是特征自己。[B, F, D] -> [B, F, D]
        out, _ = self.attention(v, v, v, need_weights=False)
        return torch.relu(out + self.residual(v))  # 残差连接:保留原来的信息


class AutoInt(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_layers=2):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.layers = nn.ModuleList([InteractingLayer(embed_dim) for _ in range(num_layers)])
        self.output = nn.Linear(len(feature_sizes) * embed_dim, 1)

    def forward(self, x):
        v = self.embedding(x)  # [B, F, D],F 是特征数,D 是向量维度
        for layer in self.layers:
            v = layer(v)       # [B, F, D]
        # 拼接后输出分数 [B]。注意这里还没有做 sigmoid,值不是概率
        return self.output(v.flatten(start_dim=1)).squeeze(1)
