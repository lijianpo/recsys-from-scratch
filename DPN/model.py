"""第 2 步:定义 DPN(Dynamic Parameterized Network,动态参数网络)模型。

    Embedding -> 特征级动态层 -> 普通全连接层 -> 动态全连接层 x 2 -> 分数
        |                                              ^
        +---- 作为上下文 z,为每条样本生成权重 --------+

核心思想:
    普通全连接层:y = W x + b,所有样本共用同一个 W
    动态全连接层:y = W(z) x + b(z),W 由上下文 z 算出来,每条样本都有自己的 W
W(z) x 里有 z 和 x 的乘积,所以能自然地学到特征交叉。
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


class DynamicLinear(nn.Module):
    """动态全连接层:准备 num_experts 套权重,根据上下文 z 决定每套用多少,混合成这条样本的权重。"""

    def __init__(self, context_dim, input_dim, output_dim, num_experts=8):
        super().__init__()
        self.select = nn.Sequential(nn.Linear(context_dim, num_experts), nn.Softmax(dim=-1))
        self.weights = nn.Parameter(torch.empty(num_experts, input_dim, output_dim))
        self.biases = nn.Parameter(torch.zeros(num_experts, output_dim))
        for weight in self.weights:
            nn.init.xavier_uniform_(weight)

    def forward(self, x, z):
        p = self.select(z)                                        # 每套权重的比例:[B, 专家数]
        weight = torch.einsum("be,eio->bio", p, self.weights)     # 每条样本自己的权重:[B, 输入, 输出]
        bias = p @ self.biases                                    # 每条样本自己的偏置:[B, 输出]
        return (x.unsqueeze(1) @ weight).squeeze(1) + bias        # [B, 输出]


class DPN(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        input_dim = len(feature_sizes) * embed_dim
        # 特征级动态层:每个特征用自己当上下文,为自己生成权重
        self.field_layer = DynamicLinear(embed_dim, embed_dim, embed_dim)
        self.linear = nn.Linear(input_dim, 128)
        # 动态全连接层:用全部特征当上下文
        self.dynamic1 = DynamicLinear(input_dim, 128, 64)
        self.dynamic2 = DynamicLinear(input_dim, 64, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        v = self.embedding(x)          # [B, 特征数, D]
        z = v.flatten(start_dim=1)     # 上下文:全部特征 [B, 特征数 * D]

        # 1. 特征级动态层:把每个特征单独当成一条数据处理,再加上原来的向量(残差连接)
        field = v.reshape(-1, self.embed_dim)                         # [B * 特征数, D]
        h = v + self.field_layer(field, field).view_as(v)             # [B, 特征数, D]

        # 2. 普通全连接层 + 两个动态全连接层
        h = torch.relu(self.linear(h.flatten(start_dim=1)))           # [B, 128]
        h = torch.relu(self.dynamic1(h, z))                           # [B, 64]
        h = torch.relu(self.dynamic2(h, z))                           # [B, 32]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(h).squeeze(1)                              # [B]
