"""第 2 步:定义 TransAct 模型(Pinterest 2023 年提出)。

    最近 20 次行为:[电影向量, 动作向量(喜欢/不喜欢), 候选电影向量] 拼在一起
                         |
                    Transformer
                         |
          最近 5 次的输出 + 所有输出的最大值 --+
    用户特征、候选电影 ------------------------+--> DCN-V2 交叉层 -> MLP -> 分数

和 BST 的区别:
    1. 历史中包含不喜欢的行为,并用 "动作向量" 区分。知道用户讨厌什么也很有用
    2. 候选电影拼到每一个历史行为上(提前融合),而不是作为序列的最后一个
    3. Transformer 的输出不是单独打分,而是和其他特征一起送进 DCN-V2
论文还有另一半:长期兴趣用离线算好的用户向量表示。这里用 user_id 的 Embedding 代替。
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


def make_mlp(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU(),
                         nn.Linear(64, 1))


class CrossLayer(nn.Module):
    """DCN-V2 的交叉层:新的 x = x0 * (W x + b) + x"""

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x0, x):
        return x0 * self.linear(x) + x


class TransAct(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16, num_latest=5):
        super().__init__()
        self.num_latest = num_latest
        self.embedding = FeatureEmbedding(user_sizes, movie_genre, embed_dim)
        self.action_table = nn.Embedding(3, embed_dim, padding_idx=0)  # 0 填充,1 不喜欢,2 喜欢
        dim = self.embedding.movie_dim
        seq_dim = dim * 2 + embed_dim  # 历史电影 + 候选电影 + 动作
        self.transformer = nn.TransformerEncoderLayer(
            seq_dim, nhead=2, dim_feedforward=64, dropout=0.1, batch_first=True)
        input_dim = self.embedding.user_dim + dim + seq_dim * (num_latest + 1)
        self.norm = nn.LayerNorm(input_dim)
        self.cross = CrossLayer(input_dim)
        self.mlp = make_mlp(input_dim)

    def forward(self, user_x, movie, history, action):
        # history、action 都是 [B, 20],第 0 个是最近的一次
        target = self.embedding.movie(movie)                                 # [B, D]
        vec = self.embedding.movie(history)                                  # [B, 20, D]
        targets = target.unsqueeze(1).expand_as(vec)
        seq = torch.cat([vec, self.action_table(action), targets], dim=2)    # [B, 20, seq_dim]

        padding = history == 0
        hidden = padding.clone()
        hidden[:, 0] = False  # 用户没有任何历史时,至少留一个位置,否则 softmax 会得到 nan
        out = self.transformer(seq, src_key_padding_mask=hidden)             # [B, 20, seq_dim]
        out = out.masked_fill(padding.unsqueeze(2), 0)                       # 填充位置清零

        latest = out[:, :self.num_latest].flatten(start_dim=1)               # 最近 5 次 [B, 5 * seq_dim]
        pooled = out.max(dim=1).values                                       # 所有行为的最大值 [B, seq_dim]
        x0 = self.norm(torch.cat([self.embedding.user(user_x), target, latest, pooled], dim=1))
        # 注意这里还没有做 sigmoid,值不是概率
        return self.mlp(self.cross(x0, x0)).squeeze(1)  # [B]
