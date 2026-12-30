"""第 2 步:定义 SIM(Search-based Interest Model,基于检索的兴趣模型)。

    全部历史 --(检索:只留同类型的)--> 长期历史 20 部 --+
                                                       +--> 注意力 -> 长期兴趣 --+
    候选电影 ------------------------------------------+-------------------------+
                                                       +--> 注意力 -> 短期兴趣 --+--> MLP -> 分数
    最近历史 -----------------------> 短期历史 20 部 --+                         |
    用户特征 --------------------------------------------------------------------+

用户的历史可能有成千上万条,全部做注意力太慢。SIM 分两步:
    1. 检索:快速从全部历史中找出和候选相关的少量行为(在 data.py 的 build_history 中)
    2. 注意力:只对检索结果做精细计算(在这个文件中,做法和 DIN 相同)
"""
import torch
import torch.nn as nn


class Attention(nn.Module):
    """计算每部历史电影的权重:和候选电影越相关,权重越大。"""

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim * 4, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, target, history, mask):
        # target:候选电影 [B, D];history:历史电影 [B, 20, D];B 是 batch 大小,D 是向量维度
        # mask:[B, 20],True 表示真实的电影,False 表示填充
        target = target.unsqueeze(1).expand_as(history)  # 复制 20 份:[B, 20, D]

        # 把两部电影的向量,以及它们的差、乘积拼在一起,交给小网络判断相关程度
        x = torch.cat([history, target, history - target, history * target], dim=2)
        score = self.mlp(x).squeeze(2)  # [B, 20]

        # 填充位置设成很小的数,softmax 之后权重就接近 0
        score = score.masked_fill(~mask, -1e9)
        return torch.softmax(score, dim=1)  # [B, 20],每行的和为 1


class SIM(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16):
        super().__init__()
        # movie_genre[i] 是第 i 部电影的类型。它不需要训练,所以用 buffer 保存
        self.register_buffer("movie_genre", movie_genre)

        self.user_embeddings = nn.ModuleList(
            [nn.Embedding(size, embed_dim) for size in user_sizes])
        # padding_idx=0:编号 0 是填充,它的向量固定为全 0
        self.movie_embedding = nn.Embedding(len(movie_genre), embed_dim, padding_idx=0)
        self.genre_embedding = nn.Embedding(int(movie_genre.max()) + 1, embed_dim, padding_idx=0)

        movie_dim = embed_dim * 2  # 电影向量 = 电影 id 向量 + 类型向量(拼接)
        self.short_attention = Attention(movie_dim)
        self.long_attention = Attention(movie_dim)
        input_dim = len(user_sizes) * embed_dim + movie_dim * 3
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def embed_movie(self, movie):
        """电影编号 -> 电影向量。候选电影和历史电影共用同一套 Embedding。"""
        genre = self.movie_genre[movie]
        return torch.cat([self.movie_embedding(movie), self.genre_embedding(genre)], dim=-1)

    def get_interest(self, attention, target, history):
        """用注意力权重对历史电影加权求和,得到兴趣向量。"""
        history_vec = self.embed_movie(history)                    # [B, 20, D]
        weight = attention(target, history_vec, mask=history > 0)  # [B, 20]
        return (weight.unsqueeze(2) * history_vec).sum(dim=1)      # [B, D]

    def forward(self, user_x, movie, short_history, long_history):
        # 1. 查 Embedding 表
        user = torch.cat([emb(user_x[:, i]) for i, emb in enumerate(self.user_embeddings)], dim=1)
        target = self.embed_movie(movie)          # 候选电影 [B, D]

        # 2. 分别计算短期兴趣和长期兴趣
        short_interest = self.get_interest(self.short_attention, target, short_history)  # [B, D]
        long_interest = self.get_interest(self.long_attention, target, long_history)     # [B, D]

        # 3. 全部拼接后送入 MLP。注意这里还没有做 sigmoid,值不是概率
        x = torch.cat([user, target, short_interest, long_interest], dim=1)
        return self.mlp(x).squeeze(1)  # [B]
