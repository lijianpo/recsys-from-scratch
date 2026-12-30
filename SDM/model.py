"""第 2 步:定义 SDM(Sequential Deep Matching)召回模型。

    最近 10 部 -> LSTM -> 自注意力 -> 用户注意力 -> 短期兴趣 --+
                                                              +--> 门控融合 -> 用户向量 --点积-- 电影向量
    更早 40 部 -> 对电影、类型分别做用户注意力 -> 长期兴趣 ---+

核心思想:短期兴趣和长期兴趣不一样,要分开处理。
    短期:最近几部电影的先后顺序很重要,用 LSTM 和自注意力仔细处理
    长期:更早的历史只要知道大致偏好,用简单的注意力汇总
    融合:用门控决定向量的每一维更相信短期还是长期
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


class UserAttention(nn.Module):
    """用户注意力:用用户画像当查询,决定每个行为的权重,然后加权求和。"""

    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)

    def forward(self, user, x, mask):
        # user:[B, D];x:[B, L, D],L 是行为个数;mask:[B, L],True 表示真实的行为
        score = torch.bmm(torch.tanh(self.query(x)), user.unsqueeze(2)).squeeze(2)  # [B, L]
        weight = torch.softmax(score.masked_fill(~mask, -1e9), dim=1)
        return (weight.unsqueeze(2) * x).sum(dim=1)                                 # [B, D]


class SDM(nn.Module):
    def __init__(self, user_sizes, genre, dim=64, short_len=10):
        super().__init__()
        self.short_len = short_len
        self.register_buffer("genre", genre)  # genre[i] 是第 i 部电影的类型
        # 电影向量表。历史中的电影和候选电影共用。编号 0 是填充,向量固定为全 0
        self.movie_table = nn.Embedding(len(genre), dim, padding_idx=0)
        nn.init.normal_(self.movie_table.weight, std=0.02)
        self.movie_table.weight.data[0] = 0
        self.genre_table = nn.Embedding(int(genre.max()) + 1, dim, padding_idx=0)
        self.profile = UserProfile(user_sizes)
        self.user_query = nn.Linear(self.profile.output_dim, dim)

        # 短期兴趣
        self.lstm = nn.LSTM(dim, dim, batch_first=True)
        self.self_attention = nn.MultiheadAttention(dim, num_heads=2, batch_first=True)
        self.short_attention = UserAttention(dim)
        # 长期兴趣
        self.long_movie_attention = UserAttention(dim)
        self.long_genre_attention = UserAttention(dim)
        self.long_output = nn.Sequential(nn.Linear(dim * 2, dim), nn.Tanh())
        # 门控
        self.gate = nn.Linear(dim * 3, dim)

    def short_interest(self, user, history):
        """history:最近 10 部 [B, 10],最右边是最近的一部。"""
        mask = history > 0
        x, _ = self.lstm(self.movie_table(history))         # 按顺序读一遍 [B, 10, D]
        padding = ~mask
        padding[:, -1] = False  # 没有任何历史时至少留一个位置,否则 softmax 会得到 nan
        x = x + self.self_attention(x, x, x, key_padding_mask=padding, need_weights=False)[0]
        return self.short_attention(user, x, mask)          # [B, D]

    def long_interest(self, user, history):
        """history:更早的 40 部 [B, 40]。分别从 "电影" 和 "类型" 两个角度汇总。"""
        mask = history > 0
        by_movie = self.long_movie_attention(user, self.movie_table(history), mask)              # [B, D]
        by_genre = self.long_genre_attention(user, self.genre_table(self.genre[history]), mask)  # [B, D]
        return self.long_output(torch.cat([by_movie, by_genre], dim=1))                          # [B, D]

    def user_vector(self, user_x, history):
        """返回用户向量 [B, D],B 是 batch 大小。"""
        user = torch.tanh(self.user_query(self.profile(user_x)))             # [B, D]
        short = self.short_interest(user, history[:, -self.short_len:])      # [B, D]
        long = self.long_interest(user, history[:, :-self.short_len])        # [B, D]
        gate = torch.sigmoid(self.gate(torch.cat([user, short, long], dim=1)))  # 0~1,每一维一个 [B, D]
        return F.normalize(gate * short + (1 - gate) * long, dim=1)          # [B, D]

    def movie_vector(self, movie):
        """候选电影的向量,长度为 1,这样点积就是余弦相似度。线上可以提前算好存起来。"""
        return F.normalize(self.movie_table(movie), dim=-1)
