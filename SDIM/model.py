"""第 2 步:定义 SDIM(Sampling-based Deep Interest Modeling,基于采样的兴趣建模)模型。

    最近 200 部历史 -> 16 组哈希签名 --+
                                       +--> 签名相同的历史电影直接相加 -> 兴趣向量 -> MLP -> 分数
    候选电影 -------> 16 组哈希签名 ---+

核心思想:连注意力都不算了。两个向量越像,哈希签名相同的可能性就越大。
所以 "把签名相同的历史加起来" 就近似等于 "按相似度加权求和",也就是注意力。
线上可以提前按签名把历史分桶加好,来一个候选电影只要查表。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class SDIM(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16, num_groups=16, bits_per_group=3):
        super().__init__()
        self.num_groups, self.bits = num_groups, bits_per_group
        self.embedding = FeatureEmbedding(user_sizes, movie_genre, embed_dim)
        dim = self.embedding.movie_dim
        # 随机方向,固定不变,不需要训练
        self.register_buffer("directions", torch.randn(dim, num_groups * bits_per_group))
        self.mlp = make_mlp(self.embedding.user_dim + dim * 2)

    @torch.no_grad()  # 哈希不需要梯度
    def signatures(self):
        """每部电影的 16 个签名:[电影数, 16]。每个签名由 3 位 0/1 组成,即 0~7 的整数。"""
        all_movies = torch.arange(len(self.embedding.movie_genre))
        bits = (self.embedding.movie(all_movies) @ self.directions > 0).long()  # [电影数, 48]
        bits = bits.view(-1, self.num_groups, self.bits)                        # [电影数, 16, 3]
        return (bits * torch.tensor([1, 2, 4])).sum(dim=2)                      # 二进制转成整数

    def get_interest(self, movie, history):
        signatures = self.signatures()
        same = signatures[history] == signatures[movie].unsqueeze(1)  # 签名是否相同 [B, 200, 16]
        same = same & (history > 0).unsqueeze(2)                      # 不要填充
        vec = self.embedding.movie(history)                           # [B, 200, D]
        # 每组签名:把签名相同的历史电影加起来,再把长度归一化为 1
        total = torch.bmm(same.float().transpose(1, 2), vec)          # [B, 16, D]
        return F.normalize(total, dim=2).mean(dim=1)                  # 16 组取平均 [B, D]

    def forward(self, user_x, movie, history):
        user = self.embedding.user(user_x)
        target = self.embedding.movie(movie)                # [B, D]
        interest = self.get_interest(movie, history.long())  # [B, D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.mlp(torch.cat([user, target, interest], dim=1)).squeeze(1)  # [B]
