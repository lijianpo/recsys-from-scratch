"""第 2 步:定义三个模型,比较处理位置偏差的不同方法。

位置偏差:排在前面的电影更容易被看到,所以点击更多,但这不代表用户更喜欢它。
如果直接用点击训练,模型会以为 "以前排前面的就是好的",越排越偏。

    Naive          P(点击) = 主模型(x)                               不处理,作为对照
    ShallowTower   P(点击) = sigmoid(主模型(x) + 位置塔(position))    YouTube 的做法,分数相加
    PAL            P(点击) = P(看到 | position) * P(喜欢 | x)         华为的做法,概率相乘

训练时使用位置;线上打分时(score 函数)只用主模型,不需要位置。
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


class MainModel(nn.Module):
    """主模型:Embedding + 多层网络。三种方法都用它。"""

    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.mlp = make_mlp(len(feature_sizes) * embed_dim)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        return self.output(self.mlp(self.embedding(x).flatten(start_dim=1))).squeeze(1)  # [B]


class Naive(nn.Module):
    """对照组:不考虑位置。"""

    def __init__(self, feature_sizes):
        super().__init__()
        self.main = MainModel(feature_sizes)

    def forward(self, x, position):
        """训练时用:返回点击概率 [B]。"""
        return torch.sigmoid(self.main(x))

    def score(self, x):
        """线上打分用:只看用户和电影,不看位置。"""
        return self.main(x)


class ShallowTower(nn.Module):
    """浅塔:用一个很小的网络学习位置的影响,和主模型的分数相加。"""

    def __init__(self, feature_sizes, num_positions=10):
        super().__init__()
        self.main = MainModel(feature_sizes)
        self.position_bias = nn.Embedding(num_positions, 1)
        nn.init.zeros_(self.position_bias.weight)

    def forward(self, x, position):
        return torch.sigmoid(self.main(x) + self.position_bias(position).squeeze(1))

    def score(self, x):
        return self.main(x)


class PAL(nn.Module):
    """PAL(Position-bias Aware Learning):点击概率 = 看到的概率 * 看到后喜欢的概率。"""

    def __init__(self, feature_sizes, num_positions=10):
        super().__init__()
        self.main = MainModel(feature_sizes)
        self.seen = nn.Embedding(num_positions, 1)
        nn.init.constant_(self.seen.weight, 2.0)  # 从 "大概率看得到" 开始,sigmoid(2) = 0.88

    def seen_prob(self, position):
        """P(看到 | position):只和位置有关。"""
        return torch.sigmoid(self.seen(position)).squeeze(1)

    def forward(self, x, position):
        return self.seen_prob(position) * torch.sigmoid(self.main(x))

    def score(self, x):
        return self.main(x)
