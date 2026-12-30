"""第 2 步:定义 BST(Behavior Sequence Transformer)模型。

    [候选电影, 历史电影 1, ..., 历史电影 20] + 位置向量
                      |
              Transformer 编码层
                      |
           候选电影位置的输出 --+
    用户特征 -------------------+--> MLP -> 分数

把候选电影和历史电影放进同一个序列,用 Transformer 让它们互相 "看"。
和 DIN 的区别:DIN 只计算候选和历史的关系;BST 还能学到历史电影之间的关系和先后顺序。
"""
import torch
import torch.nn as nn


class BST(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16, seq_len=21):
        super().__init__()
        # movie_genre[i] 是第 i 部电影的类型。它不需要训练,所以用 buffer 保存
        self.register_buffer("movie_genre", movie_genre)

        self.user_embeddings = nn.ModuleList(
            [nn.Embedding(size, embed_dim) for size in user_sizes])
        # padding_idx=0:编号 0 是填充,它的向量固定为全 0
        self.movie_embedding = nn.Embedding(len(movie_genre), embed_dim, padding_idx=0)
        self.genre_embedding = nn.Embedding(int(movie_genre.max()) + 1, embed_dim, padding_idx=0)

        movie_dim = embed_dim * 2  # 电影向量 = 电影 id 向量 + 类型向量(拼接)
        # 位置向量:Transformer 本身不知道顺序,需要告诉它每部电影排在第几个
        self.position_embedding = nn.Embedding(seq_len, movie_dim)  # 21 = 1 部候选 + 20 部历史
        self.transformer = nn.TransformerEncoderLayer(
            d_model=movie_dim, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True)
        input_dim = len(user_sizes) * embed_dim + movie_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def embed_movie(self, movie):
        """电影编号 -> 电影向量。候选电影和历史电影共用同一套 Embedding。"""
        genre = self.movie_genre[movie]
        return torch.cat([self.movie_embedding(movie), self.genre_embedding(genre)], dim=-1)

    def forward(self, user_x, movie, history):
        # 1. 用户特征
        user = torch.cat([emb(user_x[:, i]) for i, emb in enumerate(self.user_embeddings)], dim=1)

        # 2. 把候选电影放在历史电影前面,组成一个序列
        sequence = torch.cat([movie.unsqueeze(1), history], dim=1)        # [B, 21]
        position = torch.arange(sequence.shape[1])                        # 0, 1, ..., 20
        v = self.embed_movie(sequence) + self.position_embedding(position)  # [B, 21, D]

        # 3. Transformer:填充位置(编号 0)不参与注意力
        out = self.transformer(v, src_key_padding_mask=sequence == 0)     # [B, 21, D]
        interest = out[:, 0]  # 候选电影位置的输出,已经融合了相关的历史:[B, D]

        # 4. 拼接后送入 MLP。注意这里还没有做 sigmoid,值不是概率
        return self.mlp(torch.cat([user, interest], dim=1)).squeeze(1)    # [B]
