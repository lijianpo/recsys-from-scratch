"""第 2 步:定义 KarSein 模型。

                 +-> 显式部分:以整个向量为单位交叉(两层)--+
    Embedding ---+                                         +--> 相加 -> 分数
                 +-> 隐式部分:以单个数字为单位交叉(两层)--+

KarSein 来自 KAN 网络,核心是 "可以学习的激活函数":
    普通网络:激活函数固定(如 ReLU),只学习权重
    KAN:    激活函数的形状也是学出来的
KarSein 对 KAN 的改进:每个特征只用一个激活函数(更省),并直接加入两两相乘(KAN 不擅长乘法)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class LearnableActivation(nn.Module):
    """可学习的激活函数:在 -1~1 之间放几个点,学习每个点的高度,点之间用直线连起来。

    每个输入特征有自己的一条折线(也就是一次 B 样条)。
    """

    def __init__(self, num_inputs, num_points=10):
        super().__init__()
        self.num_points = num_points
        self.height = nn.Parameter(torch.randn(num_inputs, num_points) * 0.1)

    def forward(self, x):
        # x:[B, 特征数 H, D]
        # 1. 把 -1~1 换算成点的序号 0~(点数-1),如 2.3 表示在第 2 和第 3 个点之间
        position = (x.clamp(-1, 1) + 1) / 2 * (self.num_points - 1)
        left = position.detach().floor().clamp(max=self.num_points - 2).long()  # 左边的点
        ratio = position - left                                                 # 离左边的点有多远

        # 2. 取出左右两个点的高度,按距离插值:[B, H, D]
        height = self.height.expand(len(x), -1, -1)  # 第几个特征,就用第几条折线
        return height.gather(2, left) * (1 - ratio) + height.gather(2, left + 1) * ratio


class KarSeinLayer(nn.Module):
    """KarSein 交互层:两两相乘 -> 可学习的激活函数 -> 线性组合。"""

    def __init__(self, num_inputs, num_outputs, num_fields=0):
        super().__init__()
        # num_fields > 0 表示要先和最初的特征向量两两相乘
        self.multiply = num_fields > 0
        num_inputs = num_inputs * (num_fields + 1)
        self.activation = LearnableActivation(num_inputs)
        self.linear_b = nn.Linear(num_inputs, num_outputs, bias=False)
        self.linear_s = nn.Linear(num_inputs, num_outputs, bias=False)

    def forward(self, x, x0=None):
        # x:[B, H, D];x0:最初的特征向量 [B, F, D]
        if self.multiply:
            product = (x.unsqueeze(2) * x0.unsqueeze(1)).flatten(start_dim=1, end_dim=2)
            x = torch.cat([x, product], dim=1)  # 保留原来的向量,再加上乘积:[B, H * (F + 1), D]
        # 两部分相加:可学习的激活函数 + 固定的激活函数 SiLU(类似残差连接,让训练更稳定)
        out = self.linear_b(self.activation(x).transpose(1, 2)) + self.linear_s(F.silu(x).transpose(1, 2))
        return out.transpose(1, 2)  # [B, num_outputs, D]


class KarSein(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, explicit_size=12, implicit_size=64):
        super().__init__()
        num_fields = len(feature_sizes)
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        # 显式部分:每次处理整个特征向量
        self.explicit1 = KarSeinLayer(num_fields, explicit_size, num_fields)
        self.explicit2 = KarSeinLayer(explicit_size, 1, num_fields)
        self.output = nn.Linear(embed_dim, 1)
        # 隐式部分:把所有向量拆成一个个数字,不做两两相乘(数量太多)
        self.implicit1 = KarSeinLayer(num_fields * embed_dim, implicit_size)
        self.implicit2 = KarSeinLayer(implicit_size, 1)

    def forward(self, x):
        v = self.embedding(x)                                    # [B, F, D]
        explicit = self.explicit2(self.explicit1(v, v), v)       # [B, 1, D]
        explicit = self.output(explicit.squeeze(1)).squeeze(1)   # [B]

        bits = v.flatten(start_dim=1).unsqueeze(2)               # [B, F * D, 1]
        implicit = self.implicit2(self.implicit1(bits)).flatten()  # [B]
        # 注意这里还没有做 sigmoid,值不是概率
        return explicit + implicit                               # [B]
