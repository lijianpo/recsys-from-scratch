"""第 2 步:定义 DSSM 双塔模型。

    用户特征 -> 用户塔 -> 用户向量 --+
                                    +--> 点积 = 相似度(越大越可能喜欢)
    电影特征 -> 电影塔 -> 电影向量 --+

两个塔互不依赖,所以线上可以提前算好所有电影的向量,
用户来了只算一次用户向量,再找最相似的电影。这就是双塔适合召回的原因。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    """一个塔:把一组类别特征变成一个向量。用户塔和电影塔结构相同,参数不同。"""

    def __init__(self, feature_sizes, embed_dim=32, hidden_dim=128, output_dim=64):
        super().__init__()
        # 每个特征一张 Embedding 表,把编号变成向量
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, embed_dim) for size in feature_sizes])
        self.mlp = nn.Sequential(
            nn.Linear(len(feature_sizes) * embed_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        # 查 Embedding 表并拼接:[B, 特征数] -> [B, 特征数 * embed_dim],B 是 batch 大小
        x = torch.cat([emb(x[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)
        x = self.mlp(x)               # [B, output_dim]
        return F.normalize(x, dim=1)  # 把向量长度变成 1,这样点积就是余弦相似度


class DSSM(nn.Module):
    def __init__(self, user_x, movie_x):
        super().__init__()
        # 每个特征的取值个数 = 最大编号 + 1
        self.user_tower = Tower((user_x.max(dim=0).values + 1).tolist())
        self.movie_tower = Tower((movie_x.max(dim=0).values + 1).tolist())
