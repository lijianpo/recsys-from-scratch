"""第 2 步:BPR 使用的矩阵分解模型。

    分数 = 用户向量 · 电影向量 + 电影偏置

模型本身很简单,BPR 的重点在损失函数(见 train.py):
不关心分数的绝对大小,只要求 "喜欢的电影比没看过的电影分数高"。
"""
import torch
import torch.nn as nn


class BPR(nn.Module):
    def __init__(self, num_users, num_movies, dim=64):
        super().__init__()
        self.user_table = nn.Embedding(num_users, dim)
        self.movie_table = nn.Embedding(num_movies, dim)
        self.movie_bias = nn.Embedding(num_movies, 1)      # 热门电影的偏置会比较大
        nn.init.normal_(self.user_table.weight, std=0.01)
        nn.init.normal_(self.movie_table.weight, std=0.01)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(self, users, movies):
        """users、movies:[B],B 是 batch 大小。返回每一对的分数 [B]。"""
        dot = (self.user_table(users) * self.movie_table(movies)).sum(dim=1)
        return dot + self.movie_bias(movies).squeeze(1)

    def score_all(self):
        """每个用户对每部电影的分数 [用户数, 电影数]。"""
        return self.user_table.weight @ self.movie_table.weight.T + self.movie_bias.weight.T
