"""第 2 步:定义 DeepWalk 模型。

    用户行为 -> 电影关系图 -> 随机游走得到很多条路径 -> 把路径当成句子,用 word2vec 学习电影向量

和 Item2Vec 的区别:Item2Vec 的 "句子" 是真实用户的历史;
DeepWalk 的 "句子" 是在图上随机走出来的,可以把不同用户的行为串起来,
发现没有被同一个人看过、但间接相关的电影。

模型和 Item2Vec 完全相同,只有两张向量表。建图和游走在 train.py 中。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepWalk(nn.Module):
    def __init__(self, num_movies, dim=64):
        super().__init__()
        self.center = nn.Embedding(num_movies, dim)   # 作为 "中心电影" 时的向量,最后使用的就是它
        self.context = nn.Embedding(num_movies, dim)  # 作为 "上下文电影" 时的向量,只在训练时使用
        nn.init.normal_(self.center.weight, std=0.02)
        nn.init.zeros_(self.context.weight)

    def forward(self, center, positive, negatives):
        """返回损失。center、positive:[B];negatives:[B, 负样本数]。"""
        c = self.center(center)                                                      # [B, D]
        pos_score = (c * self.context(positive)).sum(dim=1)                          # [B]
        neg_score = torch.bmm(self.context(negatives), c.unsqueeze(2)).squeeze(2)    # [B, 负样本数]
        # 希望同一条路径上相近的一对分数高,随机抽的一对分数低
        return -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(dim=1)).mean()

    def movie_vectors(self):
        """所有电影的向量,长度为 1,这样点积就是余弦相似度。[电影数, D]"""
        return F.normalize(self.center.weight, dim=1)
