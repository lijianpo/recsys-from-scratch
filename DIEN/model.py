"""第 2 步:定义 DIEN(Deep Interest Evolution Network,深度兴趣演化网络)模型。

    历史电影 -> GRU -> 每一步的兴趣 -> 带注意力的 GRU(AUGRU) -> 最终兴趣 --+
                                              ^                              |
    候选电影 ---------------------------------+------------------------------+--> MLP -> 分数
    用户特征 ----------------------------------------------------------------+

DIN 只看历史里 "有什么",不关心先后顺序。
DIEN 按时间顺序读历史,学习兴趣是怎样一步步变化的。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AUGRU(nn.Module):
    """带注意力的 GRU:和候选电影越相关的历史,对兴趣的更新越大。"""

    def __init__(self, dim):
        super().__init__()
        self.update_gate = nn.Linear(dim * 2, dim)
        self.reset_gate = nn.Linear(dim * 2, dim)
        self.candidate = nn.Linear(dim * 2, dim)

    def forward(self, x, weight):
        # x:每一步的兴趣 [B, 20, D];weight:每一步的注意力权重 [B, 20]
        state = torch.zeros_like(x[:, 0])  # 最初的兴趣是全 0:[B, D]
        for t in range(x.shape[1]):        # 按时间顺序,一步一步更新
            both = torch.cat([x[:, t], state], dim=1)
            update = torch.sigmoid(self.update_gate(both))
            reset = torch.sigmoid(self.reset_gate(both))
            new = torch.tanh(self.candidate(torch.cat([x[:, t], reset * state], dim=1)))
            # 和普通 GRU 的唯一区别:更新门乘上注意力权重。
            # 填充位置的权重是 0,所以兴趣保持不变
            update = update * weight[:, t:t + 1]
            state = (1 - update) * state + update * new
        return state  # 读完全部历史后的兴趣:[B, D]


class DIEN(nn.Module):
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
        self.gru = nn.GRU(movie_dim, movie_dim, batch_first=True)
        self.attention = nn.Linear(movie_dim, movie_dim, bias=False)
        self.augru = AUGRU(movie_dim)
        input_dim = len(user_sizes) * embed_dim + movie_dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def embed_movie(self, movie):
        """电影编号 -> 电影向量。候选电影和历史电影共用同一套 Embedding。"""
        genre = self.movie_genre[movie]
        return torch.cat([self.movie_embedding(movie), self.genre_embedding(genre)], dim=-1)

    def auxiliary_loss(self, hidden, history, history_vec):
        """辅助损失:用第 t 步的兴趣,预测用户第 t+1 步喜欢哪部电影。

        正样本是真实的下一部电影,负样本是随机抽的一部电影。
        """
        negative = torch.randint(1, len(self.movie_genre), history[:, 1:].shape)
        negative_vec = self.embed_movie(negative)
        pos_score = (hidden[:, :-1] * history_vec[:, 1:]).sum(dim=2)  # 点积:[B, 19]
        neg_score = (hidden[:, :-1] * negative_vec).sum(dim=2)        # [B, 19]
        # 正样本分数越高、负样本分数越低,损失就越小
        loss = -F.logsigmoid(pos_score) - F.logsigmoid(-neg_score)
        mask = history[:, 1:] > 0                                     # 只算真实的电影
        return loss[mask].mean()

    def forward(self, user_x, movie, history):
        # 1. 查 Embedding 表
        user = torch.cat([emb(user_x[:, i]) for i, emb in enumerate(self.user_embeddings)], dim=1)
        target = self.embed_movie(movie)          # 候选电影 [B, D]
        history_vec = self.embed_movie(history)   # 历史电影 [B, 20, D]

        # 2. 兴趣提取:GRU 按时间读历史,得到每一步的兴趣
        hidden, _ = self.gru(history_vec)         # [B, 20, D]

        # 3. 计算每一步的兴趣和候选电影的相关程度
        score = (self.attention(hidden) * target.unsqueeze(1)).sum(dim=2)  # [B, 20]
        mask = history > 0                        # True 表示真实的电影,False 表示填充
        weight = torch.softmax(score.masked_fill(~mask, -1e9), dim=1) * mask

        # 4. 兴趣演化:得到和候选电影相关的最终兴趣
        interest = self.augru(hidden, weight)     # [B, D]

        # 5. 全部拼接后送入 MLP。注意这里还没有做 sigmoid,值不是概率
        x = torch.cat([user, target, interest], dim=1)
        # 辅助损失只在训练时需要
        aux_loss = self.auxiliary_loss(hidden, history, history_vec) if self.training else 0
        return self.mlp(x).squeeze(1), aux_loss   # 分数 [B],以及辅助损失
