"""第 2 步:定义 Wide & Deep 模型。

    原始特征 + 交叉特征 -> Wide(线性模型)  -> 分数 1 --+
                                                       +--> 相加 -> 最终分数
    原始特征 -> Embedding -> Deep(多层网络) -> 分数 2 --+

Wide 负责 "记忆":记住具体的规律,如 "用户 5 喜欢喜剧片"。
Deep 负责 "泛化":通过向量的相似性,推断没见过的组合。
"""
import torch
import torch.nn as nn


class Wide(nn.Module):
    """线性模型:每个特征取值对应一个权重,把样本命中的权重加起来。"""

    def __init__(self, feature_sizes):
        super().__init__()
        # 用输出维度为 1 的 Embedding 当权重表:输入编号,查出对应的权重
        self.weights = nn.ModuleList([nn.Embedding(size, 1) for size in feature_sizes])
        for table in self.weights:
            nn.init.zeros_(table.weight)  # 权重从 0 开始学
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # 查出每个特征的权重:[B, 特征数],B 是 batch 大小
        w = torch.cat([table(x[:, i]) for i, table in enumerate(self.weights)], dim=1)
        return w.sum(dim=1) + self.bias  # [B]


class Deep(nn.Module):
    """多层网络:特征先变成向量,再经过几层全连接。"""

    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, embed_dim) for size in feature_sizes])
        self.mlp = nn.Sequential(
            nn.Linear(len(feature_sizes) * embed_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, x):
        # 查 Embedding 表并拼接:[B, 特征数] -> [B, 特征数 * embed_dim]
        x = torch.cat([emb(x[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)
        return self.mlp(x).squeeze(1)  # [B, 1] -> [B]


class WideDeep(nn.Module):
    def __init__(self, wide_sizes, deep_sizes):
        super().__init__()
        self.wide = Wide(wide_sizes)
        self.deep = Deep(deep_sizes)

    def forward(self, wide_x, deep_x):
        # 两部分的分数直接相加,一起训练。注意这里还没有做 sigmoid,值不是概率
        return self.wide(wide_x) + self.deep(deep_x)  # [B]
