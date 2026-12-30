"""第 2 步:定义 Item2Vec 模型。

    word2vec:经常出现在同一句话里的词,意思相近   -> 词向量相近
    Item2Vec:经常被同一个人喜欢的电影,比较相似   -> 电影向量相近

把 "一个用户喜欢的所有电影" 看成一句话,把每部电影看成一个词,就能直接套用 word2vec。
模型只有两张向量表,没有任何网络层,也不需要用户特征。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Item2Vec(nn.Module):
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
        # 希望同一个人喜欢的一对分数高,随机抽的一对分数低
        return -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(dim=1)).mean()

    def movie_vectors(self):
        """所有电影的向量,长度为 1,这样点积就是余弦相似度。[电影数, D]"""
        return F.normalize(self.center.weight, dim=1)
