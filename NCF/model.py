"""第 2 步:定义 NCF(Neural Collaborative Filtering)模型,这里是效果最好的 NeuMF 版本。

                +-> GMF:用户向量和电影向量逐位相乘 -----------+
    用户、电影 --+                                              +--> 拼接 -> 全连接 -> 分数
                +-> MLP:用户向量和电影向量拼接 -> 多层网络 ---+

核心思想:传统的矩阵分解用点积来表示 "用户有多喜欢电影",这个规则是固定的。
NCF 把点积换成神经网络,让模型自己学习怎样匹配。

代价:用户和电影要一起送进网络,不能像双塔那样提前算好电影向量再做快速检索。
所以电影很多时不适合做召回,更适合给少量候选打分。这里只有 3883 部电影,可以全部算一遍。
"""
import torch
import torch.nn as nn


class NCF(nn.Module):
    def __init__(self, num_users, num_movies, dim=32):
        super().__init__()
        # GMF 和 MLP 各用一套向量,互不影响
        self.gmf_user, self.gmf_movie = nn.Embedding(num_users, dim), nn.Embedding(num_movies, dim)
        self.mlp_user, self.mlp_movie = nn.Embedding(num_users, dim), nn.Embedding(num_movies, dim)
        for table in (self.gmf_user, self.gmf_movie, self.mlp_user, self.mlp_movie):
            nn.init.normal_(table.weight, std=0.01)  # 从很小的随机数开始,训练更稳定
        self.mlp = nn.Sequential(nn.Linear(dim * 2, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU())
        self.output = nn.Linear(dim + 32, 1)

    def forward(self, user, movie):
        # user、movie 都是编号 [B],B 是 batch 大小
        gmf = self.gmf_user(user) * self.gmf_movie(movie)                                  # [B, 32]
        mlp = self.mlp(torch.cat([self.mlp_user(user), self.mlp_movie(movie)], dim=1))     # [B, 32]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(torch.cat([gmf, mlp], dim=1)).squeeze(1)                        # [B]
