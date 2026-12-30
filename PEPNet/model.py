"""第 2 步:定义 PEPNet(Parameter and Embedding Personalized Network)模型。

                              场景特征 -> 门控 (EPNet)
                                            |  逐位相乘
    特征 -> Embedding ----------------------+----> 每个任务一个塔 ----------> 每个任务的分数
                                                       |  每一层都逐位相乘
              用户 id、电影 id 等个性化特征 -> 门控 (PPNet)

核心思想:用很小的门控网络做 "个性化",不改动主网络的结构。
    EPNet:根据场景,调整 Embedding 的每一维。解决多场景问题
    PPNet:根据用户和电影,调整塔中每一层的输出。相当于每个用户都有自己的网络参数
门控的输出在 0~2 之间:大于 1 表示放大,小于 1 表示缩小。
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


class GateNU(nn.Module):
    """门控单元:输入个性化特征,输出 0~2 之间的缩放系数。"""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, output_dim), nn.ReLU(),
                                 nn.Linear(output_dim, output_dim), nn.Sigmoid())

    def forward(self, x):
        return 2 * self.net(x)


class PEPNet(nn.Module):
    def __init__(self, feature_sizes, num_tasks=2, embed_dim=16, tower_dims=(64, 32)):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        dim = len(feature_sizes) * embed_dim

        # EPNet 的输入:场景向量 + 所有特征向量
        self.ep_gate = GateNU(embed_dim + dim, dim)

        # 每个任务一个塔。每层配一个 PPNet 门控,输入:用户和电影的向量 + 所有特征向量
        self.towers, self.pp_gates = nn.ModuleList(), nn.ModuleList()
        self.outputs = nn.ModuleList([nn.Linear(tower_dims[-1], 1) for _ in range(num_tasks)])
        for _ in range(num_tasks):
            sizes = [dim, *tower_dims]
            self.towers.append(nn.ModuleList(
                [nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]))
            self.pp_gates.append(nn.ModuleList(
                [GateNU(embed_dim * 2 + dim, b) for b in tower_dims]))

    def forward(self, x):
        e = self.embedding(x)                                   # [B, dim]
        D = self.embed_dim
        user, movie = e[:, :D], e[:, 4 * D:5 * D]               # 第 0 个特征是用户 id,第 4 个是电影 id
        domain = e[:, -D:]                                      # 最后一个特征是场景

        # 1. EPNet:按场景调整 Embedding。
        #    detach 表示门控只使用 Embedding 的值,不通过这条路修改它,避免干扰主网络
        e = e * self.ep_gate(torch.cat([domain, e.detach()], dim=1))  # [B, dim]

        # 2. PPNet:按用户和电影调整每一层
        prior = torch.cat([user, movie, e.detach()], dim=1)
        scores = []
        for tower, gates, output in zip(self.towers, self.pp_gates, self.outputs):
            h = e
            for layer, gate in zip(tower, gates):
                h = torch.relu(layer(h)) * gate(prior)
            scores.append(output(h))
        return torch.cat(scores, dim=1)  # [B, 任务数]。注意这里还没有做 sigmoid,值不是概率
