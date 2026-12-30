"""第 2 步:定义 PFD(Privileged Features Distillation,优势特征蒸馏)的老师和学生。

    训练时:
        普通特征 + 优势特征 -> 老师 -> 老师的分数 --+
                                                    +--> 蒸馏损失:学生向老师学习
        普通特征 ------------> 学生 -> 学生的分数 --+
    线上:只用学生,不需要优势特征

核心思想:有些特征效果很好,但线上用不了。直接放进模型,线上就缺特征;不用又可惜。
PFD 让老师用这些特征,再让学生模仿老师的打分,间接获得一部分信息。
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


class Student(nn.Module):
    """学生(粗排模型):双塔结构,用户向量和电影向量做点积。

    电影向量可以提前算好,所以线上打分非常快,但用户和电影之间只有一次交叉。
    """

    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        self.user_embedding = FeatureEmbedding(feature_sizes[:4], embed_dim)   # 前 4 个是用户特征
        self.movie_embedding = FeatureEmbedding(feature_sizes[4:], embed_dim)  # 后 2 个是电影特征
        self.user_tower = nn.Sequential(nn.Linear(4 * embed_dim, 64), nn.ReLU(), nn.Linear(64, 32))
        self.movie_tower = nn.Sequential(nn.Linear(2 * embed_dim, 64), nn.ReLU(), nn.Linear(64, 32))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        user = self.user_tower(self.user_embedding(x[:, :4]).flatten(start_dim=1))      # [B, 32]
        movie = self.movie_tower(self.movie_embedding(x[:, 4:]).flatten(start_dim=1))   # [B, 32]
        return (user * movie).sum(dim=1) + self.bias  # [B]。注意这里还没有做 sigmoid,值不是概率


class Teacher(nn.Module):
    """老师:多层网络,输入普通特征和优势特征。只在训练时使用。"""

    def __init__(self, feature_sizes, num_privileged, embed_dim=16):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(len(feature_sizes) * embed_dim + num_privileged, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, privileged):
        h = torch.cat([self.embedding(x).flatten(start_dim=1), privileged], dim=1)
        return self.mlp(h).squeeze(1)  # [B]
