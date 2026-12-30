"""第 2 步:定义 EGES(Enhanced Graph Embedding with Side Information)模型。

    电影编号的向量 --+
    类型的向量 ------+--> 按重要程度加权平均 -> 电影向量 -> 用 word2vec 的方法训练
    年代的向量 ------+

DeepWalk 的问题:出现次数很少的电影,向量学不好。
EGES 加入附加信息(类型、年代):冷门电影可以借助同类型、同年代的电影学到合理的向量。
每部电影都有自己的一组权重:热门电影可以更相信编号,冷门电影更相信附加信息。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EGES(nn.Module):
    def __init__(self, movie_x, dim=64):
        super().__init__()
        self.register_buffer("movie_x", movie_x)                    # 每部电影的特征 [电影数, 3]
        num_movies, num_features = movie_x.shape
        sizes = (movie_x.max(dim=0).values + 1).tolist()            # 每个特征的取值个数
        self.tables = nn.ModuleList([nn.Embedding(size, dim) for size in sizes])
        self.attention = nn.Embedding(num_movies, num_features)     # 每部电影对每个特征的重要程度
        self.context = nn.Embedding(num_movies, dim)                # 作为 "上下文电影" 时的向量
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.02)
        nn.init.zeros_(self.attention.weight)                       # 一开始各个特征同样重要
        nn.init.zeros_(self.context.weight)

    def movie_vector(self, movie):
        """movie:[B],返回融合了附加信息的向量 [B, D]。"""
        x = self.movie_x[movie]                                                         # [B, 3]
        v = torch.stack([table(x[:, i]) for i, table in enumerate(self.tables)], dim=1)  # [B, 3, D]
        weight = torch.softmax(self.attention(movie), dim=1)                            # [B, 3]
        return (weight.unsqueeze(2) * v).sum(dim=1)                                     # [B, D]

    def forward(self, center, positive, negatives):
        """返回损失。center、positive:[B];negatives:[B, 负样本数]。"""
        c = self.movie_vector(center)                                                # [B, D]
        pos_score = (c * self.context(positive)).sum(dim=1)                          # [B]
        neg_score = torch.bmm(self.context(negatives), c.unsqueeze(2)).squeeze(2)    # [B, 负样本数]
        # 希望同一条路径上相近的一对分数高,随机抽的一对分数低
        return -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(dim=1)).mean()

    def movie_vectors(self):
        """所有电影的向量,长度为 1,这样点积就是余弦相似度。[电影数, D]"""
        return F.normalize(self.movie_vector(torch.arange(len(self.movie_x))), dim=1)
