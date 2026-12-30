"""第 2 步:定义 Rocket Launching(火箭发射)模型。

                              +-> 轻网络(1 个小隐藏层)  -> 分数 --+
    特征 -> 共享的 Embedding -+                                   +--> 提示损失:轻网络模仿助推网络
                              +-> 助推网络(3 个大隐藏层)-> 分数 --+

核心思想:线上要求快,只能用小网络;但小网络自己学,效果差一些。
训练时让一个大网络(助推器)全程陪着小网络(火箭)一起学:
    1. 共享 Embedding:大网络帮忙把 Embedding 学得更好
    2. 提示损失:小网络模仿大网络的打分
训练完成后扔掉助推器,线上只用小网络。
和一般蒸馏的区别:不需要先训练好老师,两个网络同时训练,一次完成。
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


class RocketLaunching(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)  # 两个网络共享
        input_dim = len(feature_sizes) * embed_dim
        self.light = nn.Sequential(nn.Linear(input_dim, 16), nn.ReLU(), nn.Linear(16, 1))
        self.booster = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(),
                                     nn.Linear(256, 128), nn.ReLU(),
                                     nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        """线上打分:只用轻网络。注意这里还没有做 sigmoid,值不是概率。"""
        return self.light(self.embedding(x).flatten(start_dim=1)).squeeze(1)  # [B]

    def forward_both(self, x):
        """训练时:两个网络都计算。"""
        h = self.embedding(x).flatten(start_dim=1)  # [B, input_dim]
        return self.light(h).squeeze(1), self.booster(h).squeeze(1)  # 都是 [B]

    def forward_booster(self, x):
        """只用助推网络打分,用来参考。"""
        return self.forward_both(x)[1]
