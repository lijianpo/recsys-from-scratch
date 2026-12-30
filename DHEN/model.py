"""第 2 步:定义 DHEN(Deep and Hierarchical Ensemble Network,深度层次集成网络)模型。

    每一层:
              +-> 交叉模块(DCN-V2)--+
    输入 -----+-> 自注意力模块 -------+--> 相加 -> 加上输入(残差)-> 归一化 -> 下一层
              +-> 全连接模块 ---------+

核心思想:不同的交叉方法各有长处,没有一种在所有数据上都最好。
DHEN 在每一层里同时使用几种不同的模块,再一层一层叠起来,
这样第二层的自注意力就能处理第一层交叉模块的结果。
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


class CrossModule(nn.Module):
    """交叉模块:x * (W x + b)。"""

    def __init__(self, num_fields, embed_dim):
        super().__init__()
        self.linear = nn.Linear(num_fields * embed_dim, num_fields * embed_dim)

    def forward(self, v):
        x = v.flatten(start_dim=1)                 # [B, 特征数 * D]
        return (x * self.linear(x)).view_as(v)     # [B, 特征数, D]


class AttentionModule(nn.Module):
    """自注意力模块:每个特征去看其他特征,和 AutoInt 相同。"""

    def __init__(self, embed_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads=2, batch_first=True)

    def forward(self, v):
        return self.attention(v, v, v, need_weights=False)[0]  # [B, 特征数, D]


class DeepModule(nn.Module):
    """全连接模块:普通的一层网络。"""

    def __init__(self, num_fields, embed_dim):
        super().__init__()
        dim = num_fields * embed_dim
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())

    def forward(self, v):
        return self.net(v.flatten(start_dim=1)).view_as(v)  # [B, 特征数, D]


class DHENLayer(nn.Module):
    def __init__(self, num_fields, embed_dim):
        super().__init__()
        self.interactions = nn.ModuleList([CrossModule(num_fields, embed_dim),
                                           AttentionModule(embed_dim),
                                           DeepModule(num_fields, embed_dim)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, v):
        # 几个模块的结果相加,再加上输入本身(残差),最后归一化
        return self.norm(sum(module(v) for module in self.interactions) + v)  # [B, 特征数, D]


class DHEN(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_layers=2):
        super().__init__()
        num_fields = len(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.layers = nn.Sequential(*[DHENLayer(num_fields, embed_dim) for _ in range(num_layers)])
        self.mlp = make_mlp(num_fields * embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        v = self.layers(self.embedding(x))  # [B, 特征数, D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(self.mlp(v.flatten(start_dim=1))).squeeze(1)  # [B]
