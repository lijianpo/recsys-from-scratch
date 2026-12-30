"""第 2 步:定义 FinalMLP 模型。

                 +-> 门控 1(看用户特征)-> 多层网络 1 -> o1 --+
    Embedding ---+                                          +--> 双线性融合 -> 分数
                 +-> 门控 2(看电影特征)-> 多层网络 2 -> o2 --+

FinalMLP 发现:两个普通的多层网络并联,只要做好两件事,就能超过很多复杂的模型:
    1. 门控:让两个网络看到的输入不一样,各学各的
    2. 双线性融合:让两个网络的输出互相相乘,而不是简单相加
"""
import torch
import torch.nn as nn

# FEATURES 的前 4 个是用户特征,后 2 个是电影特征
NUM_USER_FEATURES = 4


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


class FeatureGate(nn.Module):
    """门控:根据条件特征,决定输入的每一维放大还是缩小。"""

    def __init__(self, condition_dim, input_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(condition_dim, 64), nn.ReLU(),
                                 nn.Linear(64, input_dim), nn.Sigmoid())

    def forward(self, condition, x):
        # sigmoid 输出 0~1,乘以 2 变成 0~2:小于 1 是缩小,大于 1 是放大
        return x * 2 * self.net(condition)


class BilinearFusion(nn.Module):
    """双线性融合:分数 = w1·o1 + w2·o2 + o1·W·o2。最后一项让两个网络的输出互相相乘。

    为了减少参数,把 o1、o2 各切成几段(多头),每段单独相乘再加起来。
    """

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.linear1 = nn.Linear(dim, 1)
        self.linear2 = nn.Linear(dim, 1)
        head_dim = dim // num_heads
        self.w = nn.Parameter(torch.empty(num_heads, head_dim, head_dim))
        nn.init.xavier_uniform_(self.w)

    def forward(self, o1, o2):
        a = o1.view(len(o1), self.num_heads, 1, -1)   # [B, 头数, 1, head_dim]
        b = o2.view(len(o2), self.num_heads, -1, 1)   # [B, 头数, head_dim, 1]
        cross = (a @ self.w @ b).flatten(start_dim=1).sum(dim=1)       # [B]
        return (self.linear1(o1) + self.linear2(o2)).squeeze(1) + cross  # [B]


def make_mlp(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


class FinalMLP(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, num_heads=4):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        input_dim = len(feature_sizes) * embed_dim
        user_dim = NUM_USER_FEATURES * embed_dim
        self.gate1 = FeatureGate(user_dim, input_dim)
        self.gate2 = FeatureGate(input_dim - user_dim, input_dim)
        self.mlp1 = make_mlp(input_dim)
        self.mlp2 = make_mlp(input_dim)
        self.fusion = BilinearFusion(64, num_heads)

    def forward(self, x):
        v = self.embedding(x)                                     # [B, 特征数, embed_dim]
        user = v[:, :NUM_USER_FEATURES].flatten(start_dim=1)      # 用户特征
        movie = v[:, NUM_USER_FEATURES:].flatten(start_dim=1)     # 电影特征
        v = v.flatten(start_dim=1)                                # [B, input_dim]

        o1 = self.mlp1(self.gate1(user, v))   # 从用户的角度看:[B, 64]
        o2 = self.mlp2(self.gate2(movie, v))  # 从电影的角度看:[B, 64]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.fusion(o1, o2)            # [B]
