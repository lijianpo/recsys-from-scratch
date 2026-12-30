"""第 2 步:定义 Wukong(悟空)模型,Meta 2024 年提出。

    每一层:
              +-> FM 模块:特征两两点积 -> 小网络 -> 4 个新向量 --+
    输入 -----+                                                   +--> 拼接 -> 残差 -> 归一化 -> 下一层
              +-> 线性压缩模块:直接加权组合 -> 4 个新向量 -------+

核心思想:像大语言模型一样,通过堆叠相同的层来变强(scaling law,规模定律)。
第 1 层做二阶交叉;第 2 层对交叉的结果再交叉,最高到四阶;第 3 层最高到八阶。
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


class FMBlock(nn.Module):
    """FM 模块:先算特征之间的点积,再用小网络变成几个新的向量。"""

    def __init__(self, num_inputs, num_outputs, embed_dim, rank=4):
        super().__init__()
        self.num_outputs = num_outputs
        self.project = nn.Linear(num_inputs, rank, bias=False)
        self.net = nn.Sequential(nn.LayerNorm(num_inputs * rank),
                                 nn.Linear(num_inputs * rank, num_outputs * embed_dim), nn.ReLU())

    def forward(self, v):
        # 特征很多时,两两点积的数量太大。先把所有特征压缩成 rank 个代表,只和代表做点积
        proxy = self.project(v.transpose(1, 2))        # [B, D, rank]
        dots = torch.bmm(v, proxy)                     # [B, 输入个数, rank]
        out = self.net(dots.flatten(start_dim=1))
        return out.view(len(v), self.num_outputs, -1)  # [B, 输出个数, D]


class WukongLayer(nn.Module):
    def __init__(self, num_inputs, embed_dim, num_outputs=8):
        super().__init__()
        half = num_outputs // 2
        self.fm = FMBlock(num_inputs, half, embed_dim)
        self.compress = nn.Linear(num_inputs, half, bias=False)          # 线性压缩模块
        self.residual = nn.Linear(num_inputs, num_outputs, bias=False)   # 让残差的个数对得上
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, v):
        compressed = self.compress(v.transpose(1, 2)).transpose(1, 2)  # [B, 4, D]
        residual = self.residual(v.transpose(1, 2)).transpose(1, 2)    # [B, 8, D]
        return self.norm(torch.cat([self.fm(v), compressed], dim=1) + residual)  # [B, 8, D]


class Wukong(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_layers=3):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        layers = [WukongLayer(len(feature_sizes), embed_dim)]  # 第一层的输入是 6 个特征向量
        layers += [WukongLayer(8, embed_dim) for _ in range(num_layers - 1)]
        self.layers = nn.Sequential(*layers)
        self.mlp = make_mlp(8 * embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.layers(self.embedding(x))  # [B, 8, D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(self.mlp(v.flatten(start_dim=1))).squeeze(1)  # [B]
