"""第 2 步:定义 YoutubeDNN 召回模型。

    历史电影 -> Embedding -> 取平均 --+
                                      +--> 多层网络 -> 用户向量 --+
    用户画像 -> Embedding ------------+                           +--> 点积 = 相似度
    候选电影 -> Embedding ----------------------------------------+

和 DSSM 的区别:DSSM 用 user_id 的向量记住每个用户;
YoutubeDNN 用 "看过什么" 来表示用户。用户有了新行为,向量马上就会变化,不用重新训练。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UserProfile(nn.Module):
    """用户画像(性别、年龄、职业):每个特征查一张 Embedding 表,然后拼接。"""

    def __init__(self, user_sizes, embed_dim=16):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(size, embed_dim) for size in user_sizes])
        self.output_dim = len(user_sizes) * embed_dim

    def forward(self, user_x):
        return torch.cat([t(user_x[:, i]) for i, t in enumerate(self.tables)], dim=1)  # [B, 48]


class YoutubeDNN(nn.Module):
    def __init__(self, user_sizes, num_movies, dim=64):
        super().__init__()
        # 电影向量表。历史中的电影和候选电影共用。编号 0 是填充,向量固定为全 0
        self.movie_table = nn.Embedding(num_movies + 1, dim, padding_idx=0)
        nn.init.normal_(self.movie_table.weight, std=0.02)
        self.movie_table.weight.data[0] = 0
        self.profile = UserProfile(user_sizes)
        self.mlp = nn.Sequential(nn.Linear(dim + self.profile.output_dim, 128), nn.ReLU(),
                                 nn.Linear(128, dim))

    def user_vector(self, user_x, history):
        """返回用户向量 [B, D],B 是 batch 大小。"""
        # 历史电影的向量取平均(不算填充)。clamp 避免没有历史时除以 0
        count = (history > 0).sum(dim=1, keepdim=True).clamp(min=1)   # 真实的电影数 [B, 1]
        average = self.movie_table(history).sum(dim=1) / count        # [B, 50, D] -> [B, D]
        x = self.mlp(torch.cat([average, self.profile(user_x)], dim=1))
        return F.normalize(x, dim=1)                                  # [B, D]

    def movie_vector(self, movie):
        """候选电影的向量,长度为 1,这样点积就是余弦相似度。线上可以提前算好存起来。"""
        return F.normalize(self.movie_table(movie), dim=-1)
