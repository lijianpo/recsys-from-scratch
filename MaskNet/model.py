"""第 2 步:定义 MaskNet 模型(并行版本)。

                          +-> MaskBlock 1 --+
    特征 -> Embedding ----+-> MaskBlock 2 --+--> 拼接 -> 多层网络 -> 分数
                          +-> MaskBlock 3 --+

核心思想:多层网络只会做加法,MaskNet 给它加上乘法。
每个 MaskBlock 先根据这条样本的全部特征算出一个 "掩码"(mask),
再和归一化后的向量逐位相乘:重要的位置放大,不重要的位置缩小。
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


class MaskBlock(nn.Module):
    def __init__(self, input_dim, output_dim=64):
        super().__init__()
        # 掩码网络:先变宽再变回来,输出和输入一样长
        self.mask = nn.Sequential(nn.Linear(input_dim, input_dim * 2), nn.ReLU(),
                                  nn.Linear(input_dim * 2, input_dim))
        self.hidden = nn.Sequential(nn.Linear(input_dim, output_dim, bias=False),
                                    nn.LayerNorm(output_dim), nn.ReLU())

    def forward(self, embedding, normed):
        mask = self.mask(embedding)         # 根据整条样本生成掩码:[B, input_dim]
        return self.hidden(mask * normed)   # 逐位相乘,再过一层网络:[B, output_dim]


class MaskNet(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_blocks=3):
        super().__init__()
        input_dim = len(feature_sizes) * embed_dim
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)  # 对每个特征的向量单独归一化
        self.blocks = nn.ModuleList([MaskBlock(input_dim) for _ in range(num_blocks)])
        self.mlp = make_mlp(num_blocks * 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.embedding(x)                      # [B, 特征数, D]
        embedding = v.flatten(start_dim=1)         # [B, input_dim]
        normed = self.norm(v).flatten(start_dim=1)  # [B, input_dim]
        h = torch.cat([block(embedding, normed) for block in self.blocks], dim=1)  # [B, 3 * 64]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(self.mlp(h)).squeeze(1)  # [B]
