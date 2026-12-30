"""第 2 步:定义 STAR(Star Topology Adaptive Recommender,星型拓扑自适应推荐)模型。

                    场景 0 的参数
                         |
    场景 3 的参数 --- 共享参数 --- 场景 1 的参数       每个场景实际使用的权重 = 共享权重 * 场景权重
                         |
                    场景 2 的参数

多场景问题:同一个 App 有很多频道,每个频道的用户习惯不同。
    每个频道单独训练一个模型:小频道的数据太少
    所有频道共用一个模型:学不到各频道的特点
STAR 的办法:中间一套共享参数用全部数据学共性,每个场景再有一套自己的参数学特性,两者相乘。
"""
import torch
import torch.nn as nn


class FeatureEmbedding(nn.Module):
    """每个特征一张 Embedding 表,查表后拼接成一个长向量。"""

    def __init__(self, feature_sizes, embed_dim):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(int(size), embed_dim) for size in feature_sizes])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.01)  # 从很小的随机数开始,训练更稳定

    def forward(self, x):
        # [B, 特征数] -> [B, 特征数 * embed_dim],B 是 batch 大小
        return torch.cat([table(x[:, i]) for i, table in enumerate(self.tables)], dim=1)


class PartitionedNorm(nn.Module):
    """分区归一化:每个场景用自己的均值和方差,而不是所有场景混在一起算。"""

    def __init__(self, dim, num_domains):
        super().__init__()
        self.norms = nn.ModuleList([nn.BatchNorm1d(dim, affine=False) for _ in range(num_domains)])
        self.shared_scale = nn.Parameter(torch.ones(dim))
        self.shared_shift = nn.Parameter(torch.zeros(dim))
        self.domain_scale = nn.Parameter(torch.ones(num_domains, dim))
        self.domain_shift = nn.Parameter(torch.zeros(num_domains, dim))

    def forward(self, x, d):
        x = self.norms[d](x)
        return x * self.shared_scale * self.domain_scale[d] + self.shared_shift + self.domain_shift[d]


class StarLinear(nn.Module):
    """星型全连接层:权重 = 共享权重 * 场景权重,偏置 = 共享偏置 + 场景偏置。"""

    def __init__(self, input_dim, output_dim, num_domains):
        super().__init__()
        self.shared = nn.Linear(input_dim, output_dim)
        # 场景权重从 1 开始、偏置从 0 开始,即一开始所有场景都等于共享网络
        self.domain_weight = nn.Parameter(torch.ones(num_domains, output_dim, input_dim))
        self.domain_bias = nn.Parameter(torch.zeros(num_domains, output_dim))

    def forward(self, x, d):
        weight = self.shared.weight * self.domain_weight[d]  # 逐元素相乘
        bias = self.shared.bias + self.domain_bias[d]
        return nn.functional.linear(x, weight, bias)


class STAR(nn.Module):
    def __init__(self, feature_sizes, num_domains=4, embed_dim=16):
        super().__init__()
        self.num_domains = num_domains
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        dim = len(feature_sizes) * embed_dim
        self.norm = PartitionedNorm(dim, num_domains)
        self.layers = nn.ModuleList([StarLinear(dim, 128, num_domains),
                                     StarLinear(128, 64, num_domains),
                                     StarLinear(64, 1, num_domains)])
        # 辅助网络:很小的网络,直接看场景编号,让场景信息更容易影响最终分数
        self.auxiliary = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def domain_forward(self, x, d):
        """第 d 个场景的网络。"""
        x = self.norm(x, d)
        x = torch.relu(self.layers[0](x, d))
        x = torch.relu(self.layers[1](x, d))
        return self.layers[2](x, d).squeeze(1)

    def forward(self, x):
        domain = x[:, -1]           # 最后一个特征是场景编号 [B]
        x = self.embedding(x)       # [B, dim]
        score = torch.zeros(len(x))
        for d in range(self.num_domains):
            index = (domain == d).nonzero().squeeze(1)  # 属于第 d 个场景的样本
            if len(index) > 0:
                score[index] = self.domain_forward(x[index], d)
        # 注意这里还没有做 sigmoid,值不是概率
        return score + self.auxiliary(x).squeeze(1)  # [B]
