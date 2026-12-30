"""第 2 步:定义 ETA(End-to-end Target Attention,端到端目标注意力)模型。

    最近 200 部历史 -> SimHash 指纹 --+
                                      +--> 比较指纹,选最像的 20 部 -> 注意力 -> 兴趣向量 -> MLP -> 分数
    候选电影 -------> SimHash 指纹 ---+

核心思想:SIM 用 "类型相同" 这种固定规则检索,规则和模型学到的向量无关。
ETA 直接用向量检索:把每个向量变成一串 0/1 指纹,指纹越像,向量方向越接近。
比较指纹只需要数有几位相同,非常快。向量更新后指纹跟着更新,检索和打分始终一致。
"""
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


class Attention(nn.Module):
    """计算每部历史电影的权重:和候选电影越相关,权重越大。"""

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim * 4, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, target, history, mask):
        # target:候选电影 [B, D];history:历史电影 [B, L, D];L 是历史长度
        # mask:[B, L],True 表示真实的电影,False 表示填充
        target = target.unsqueeze(1).expand_as(history)  # 复制 L 份:[B, L, D]

        # 把两部电影的向量,以及它们的差、乘积拼在一起,交给小网络判断相关程度
        x = torch.cat([history, target, history - target, history * target], dim=2)
        score = self.mlp(x).squeeze(2)  # [B, L]

        # 填充位置设成很小的数,softmax 之后权重就接近 0
        score = score.masked_fill(~mask, -1e9)
        return torch.softmax(score, dim=1)  # [B, L],每行的和为 1


def make_mlp(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU(),
                         nn.Linear(64, 1))


class ETA(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16, num_bits=64, top_k=20):
        super().__init__()
        self.top_k = top_k
        self.embedding = FeatureEmbedding(user_sizes, movie_genre, embed_dim)
        dim = self.embedding.movie_dim
        # SimHash 的随机方向,固定不变,不需要训练
        self.register_buffer("directions", torch.randn(dim, num_bits))
        self.attention = Attention(dim)
        self.mlp = make_mlp(self.embedding.user_dim + dim * 2)

    @torch.no_grad()  # 检索只是挑选,不需要梯度
    def search(self, movie, history):
        """从 200 部历史中选出和候选电影最像的 20 部,返回它们的编号 [B, 20]。"""
        # 1. 计算所有电影的指纹:在每个随机方向的正面记 1,反面记 -1。[电影数, 64]
        all_movies = torch.arange(len(self.embedding.movie_genre))
        codes = torch.where(self.embedding.movie(all_movies) @ self.directions > 0, 1.0, -1.0)

        # 2. 指纹的点积 = 相同位数 - 不同位数,越大越像
        similarity = torch.bmm(codes[history], codes[movie].unsqueeze(2)).squeeze(2)  # [B, 200]
        similarity = similarity.masked_fill(history == 0, -1e9)                       # 填充排到最后

        # 3. 取最像的 20 部。历史不足 20 部时会选到填充,后面的注意力会忽略它们
        index = similarity.topk(self.top_k, dim=1).indices
        return history.gather(1, index)

    def forward(self, user_x, movie, history):
        history = self.search(movie, history.long())      # [B, 200] -> [B, 20]

        # 后面和 DIN 完全相同
        user = self.embedding.user(user_x)
        target = self.embedding.movie(movie)              # [B, D]
        vec = self.embedding.movie(history)               # [B, 20, D]
        weight = self.attention(target, vec, history > 0)  # [B, 20]
        interest = (weight.unsqueeze(2) * vec).sum(dim=1)  # [B, D]
        # 注意这里还没有做 sigmoid,值不是概率
        return self.mlp(torch.cat([user, target, interest], dim=1)).squeeze(1)  # [B]
