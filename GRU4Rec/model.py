"""第 2 步:定义 GRU4Rec 召回模型。

    最近 20 部电影 -> Embedding -> GRU 按顺序读一遍 -> 最后的状态 = 用户向量 --点积-- 电影向量

GRU(门控循环单元)像一个人按顺序看记录:每看一部,就更新一次记忆,
由 "门" 决定忘掉多少旧的、记住多少新的。它是最早用在推荐上的序列模型之一。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GRU4Rec(nn.Module):
    def __init__(self, num_movies, dim=64, seq_len=20):
        super().__init__()
        self.seq_len = seq_len
        # 电影向量表。历史中的电影和候选电影共用。编号 0 是填充,向量固定为全 0
        self.movie_table = nn.Embedding(num_movies + 1, dim, padding_idx=0)
        nn.init.normal_(self.movie_table.weight, std=0.02)
        self.movie_table.weight.data[0] = 0
        self.gru = nn.GRU(dim, 128, batch_first=True)
        self.output = nn.Linear(128, dim)

    def user_vector(self, history):
        """返回用户向量 [B, D],B 是 batch 大小。"""
        x = self.movie_table(history[:, -self.seq_len:])   # 只看最近 20 部 [B, 20, D]
        _, state = self.gru(x)                             # 读完整个序列后的状态 [1, B, 128]
        return F.normalize(self.output(state[0]), dim=1)   # [B, D]

    def movie_vector(self, movie):
        """候选电影的向量,长度为 1,这样点积就是余弦相似度。线上可以提前算好存起来。"""
        return F.normalize(self.movie_table(movie), dim=-1)
