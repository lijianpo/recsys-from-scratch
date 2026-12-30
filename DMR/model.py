"""第 2 步:定义 DMR(Deep Match to Rank)模型。

    用户历史 -> 用户向量 --点积-- 候选电影     -> 相关度 1(用户和电影)--+
    用户历史 --注意力-- 候选电影 -> 分数求和   -> 相关度 2(电影和电影)--+--> MLP -> 分数
                                -> 加权求和   -> 兴趣向量 -------------+
    用户特征、候选电影 -------------------------------------------------+

核心思想:召回模型(如 DSSM)擅长回答 "用户和电影匹不匹配"。
DMR 把这种匹配度算出来,作为特征直接交给精排模型。
为了让用户向量学得更好,还有一个辅助任务:用前面的历史预测最后喜欢的那部电影。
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


class DMR(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16, history_len=20):
        super().__init__()
        self.embedding = FeatureEmbedding(user_sizes, movie_genre, embed_dim)
        dim = self.embedding.movie_dim
        # 位置向量:1 表示最近看的一部,2 表示倒数第二部,...。越近的行为通常越重要
        self.position_table = nn.Embedding(history_len + 1, dim, padding_idx=0)

        # 第一部分:用户和电影的匹配
        self.user_attention = nn.Sequential(nn.Linear(dim * 2, 32), nn.Tanh(), nn.Linear(32, 1))
        self.user_output = nn.Sequential(nn.Linear(dim, dim), nn.Tanh())
        self.match_table = nn.Embedding(len(movie_genre), dim)  # 电影用于匹配的向量
        nn.init.normal_(self.match_table.weight, std=0.02)

        # 第二部分:历史电影和候选电影的匹配
        self.item_attention = nn.Sequential(nn.Linear(dim * 3, 32), nn.Tanh(), nn.Linear(32, 1))

        self.mlp = make_mlp(self.embedding.user_dim + dim * 2 + 2)

    def user_vector(self, history):
        """历史 -> 用户向量 [B, D]。这里看不到候选电影,和召回模型的用户塔一样。"""
        mask = history > 0
        length = mask.sum(dim=1, keepdim=True)
        index = torch.arange(history.shape[1])
        position = self.position_table((length - index).clamp(min=0))         # [B, 20, D]
        vec = self.embedding.movie(history)                                   # [B, 20, D]
        score = self.user_attention(torch.cat([vec, position], dim=2)).squeeze(2)
        weight = torch.softmax(score.masked_fill(~mask, -1e9), dim=1)         # [B, 20]
        return self.user_output((weight.unsqueeze(2) * vec).sum(dim=1)), vec, position, mask

    def forward(self, user_x, movie, history):
        user = self.embedding.user(user_x)
        target = self.embedding.movie(movie)                                  # [B, D]

        # 相关度 1:用户向量和候选电影的点积
        user_vec, vec, position, mask = self.user_vector(history)
        match1 = (user_vec * self.match_table(movie)).sum(dim=1, keepdim=True)  # [B, 1]

        # 相关度 2:每部历史电影和候选电影的注意力分数之和
        targets = target.unsqueeze(1).expand_as(vec)
        score = self.item_attention(torch.cat([vec, targets, position], dim=2)).squeeze(2)  # [B, 20]
        match2 = score.masked_fill(~mask, 0).sum(dim=1, keepdim=True)         # [B, 1]
        weight = torch.softmax(score.masked_fill(~mask, -1e9), dim=1)
        interest = (weight.unsqueeze(2) * vec).sum(dim=1)                     # [B, D]

        # 注意这里还没有做 sigmoid,值不是概率
        return self.mlp(torch.cat([user, target, interest, match1, match2], dim=1)).squeeze(1)  # [B]

    def auxiliary_loss(self, history, num_negatives=200):
        """辅助任务:用前面的历史,从一批电影中找出最后喜欢的那部。"""
        length = (history > 0).sum(dim=1)
        history, length = history[length >= 2], length[length >= 2]  # 至少要有 2 部才能构造
        rows, last = torch.arange(len(history)), length - 1
        label = history[rows, last]                                  # 最后喜欢的电影 [B]
        previous = history.clone()
        previous[rows, last] = 0                                     # 从输入中去掉答案

        user_vec = self.user_vector(previous)[0]                                   # [B, D]
        positive = (user_vec * self.match_table(label)).sum(dim=1, keepdim=True)   # [B, 1]
        negatives = torch.randint(1, self.match_table.num_embeddings, (num_negatives,))
        negative = user_vec @ self.match_table(negatives).T                        # [B, 200]
        scores = torch.cat([positive, negative], dim=1)
        return F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long))  # 答案在第 0 列
