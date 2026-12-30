"""第 2 步:定义 TWIN(TWo-stage Interest Network,两阶段兴趣网络)模型。

    最近 200 部历史 --(相关度函数)--> 选最高的 20 部 --(同一个相关度函数)--> 加权求和 -> 兴趣 -> MLP -> 分数
                        第一阶段 GSU                        第二阶段 ESU

核心思想:SIM 的两个阶段用不同的标准:第一阶段按类型粗筛,第二阶段按注意力细算。
第二阶段认为重要的行为,可能在第一阶段就被错误地丢掉了。
TWIN("双胞胎")让两个阶段使用完全相同的相关度函数和参数,目标一致。

难点是 200 部历史都用注意力来算会很慢。TWIN 把历史行为的特征分成两类:
    1. 电影自身的特征(id、类型):对所有用户都一样,变换结果可以提前算好存起来
    2. 用户和电影的交叉特征(如多久以前看的):每个只压缩成一个数,作为偏置直接加到分数上
"""
import math

import torch
import torch.nn as nn


class FeatureEmbedding(nn.Module):
    """把用户特征和电影编号变成向量。"""

    def __init__(self, user_sizes, movie_genre, embed_dim):
        super().__init__()
        # movie_genre[i] 是第 i 部电影的类型。它不需要训练,所以用 buffer 保存
        self.register_buffer("movie_genre", movie_genre)
        self.user_tables = nn.ModuleList([nn.Embedding(size, embed_dim) for size in user_sizes])
        # padding_idx=0:编号 0 是填充,它的向量固定为全 0
        self.movie_table = nn.Embedding(len(movie_genre), embed_dim, padding_idx=0)
        self.genre_table = nn.Embedding(int(movie_genre.max()) + 1, embed_dim, padding_idx=0)
        self.user_dim = len(user_sizes) * embed_dim
        self.movie_dim = embed_dim * 2  # 电影向量 = 电影 id 向量 + 类型向量(拼接)

    def user(self, user_x):
        return torch.cat([t(user_x[:, i]) for i, t in enumerate(self.user_tables)], dim=1)  # [B, user_dim]

    def movie(self, movie):
        """候选电影和历史电影共用同一套 Embedding。"""
        genre = self.movie_genre[movie]
        return torch.cat([self.movie_table(movie), self.genre_table(genre)], dim=-1)  # [..., D]


def make_mlp(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU(),
                         nn.Linear(64, 1))


class TWIN(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16, top_k=20, num_buckets=9):
        super().__init__()
        self.top_k = top_k
        self.embedding = FeatureEmbedding(user_sizes, movie_genre, embed_dim)
        dim = self.embedding.movie_dim
        self.query = nn.Linear(dim, dim, bias=False)  # 变换候选电影
        self.key = nn.Linear(dim, dim, bias=False)    # 变换历史电影
        self.value = nn.Linear(dim, dim, bias=False)
        # 交叉特征的偏置:行为距今多远(分 9 个桶)、类型和候选电影是否相同
        self.recency_bias = nn.Embedding(num_buckets, 1)
        self.genre_bias = nn.Embedding(2, 1)
        nn.init.zeros_(self.recency_bias.weight)
        nn.init.zeros_(self.genre_bias.weight)
        self.mlp = make_mlp(self.embedding.user_dim + dim * 2)

    def relevance(self, movie, history, recency):
        """相关度函数,两个阶段共用。返回每部历史电影的分数 [B, L],L 是历史长度。"""
        q = self.query(self.embedding.movie(movie))    # [B, D]
        k = self.key(self.embedding.movie(history))    # [B, L, D]
        score = torch.bmm(k, q.unsqueeze(2)).squeeze(2) / math.sqrt(q.shape[1])
        genre = self.embedding.movie_genre
        same_genre = (genre[history] == genre[movie].unsqueeze(1)).long()
        score = score + self.recency_bias(recency).squeeze(2) + self.genre_bias(same_genre).squeeze(2)
        return score.masked_fill(history == 0, -1e9)   # 填充的分数设为很小的数

    def forward(self, user_x, movie, history):
        history = history.long()                       # [B, 200]
        # 行为距今第几部,取对数分桶:1 -> 1, 2~3 -> 2, 4~7 -> 3, ..., 128~200 -> 8,填充 -> 0
        length = (history > 0).sum(dim=1, keepdim=True)
        distance = (length - torch.arange(history.shape[1])).clamp(min=0)
        recency = torch.where(distance > 0, torch.log2(distance.clamp(min=1).float()).long() + 1, 0)

        # 第一阶段 GSU:给 200 部历史打分,选出最高的 20 部。只是挑选,不需要梯度
        with torch.no_grad():
            index = self.relevance(movie, history, recency).topk(self.top_k, dim=1).indices
        history, recency = history.gather(1, index), recency.gather(1, index)  # [B, 20]

        # 第二阶段 ESU:用同一个函数再算一遍(这次有梯度),加权求和
        weight = torch.softmax(self.relevance(movie, history, recency), dim=1)  # [B, 20]
        value = self.value(self.embedding.movie(history))                       # [B, 20, D]
        interest = (weight.unsqueeze(2) * value).sum(dim=1)                     # [B, D]
        interest = interest * (history > 0).any(dim=1, keepdim=True)            # 没有历史时为 0

        x = torch.cat([self.embedding.user(user_x), self.embedding.movie(movie), interest], dim=1)
        # 注意这里还没有做 sigmoid,值不是概率
        return self.mlp(x).squeeze(1)  # [B]
