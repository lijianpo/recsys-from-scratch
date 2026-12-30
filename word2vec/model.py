"""第 2 步:定义 word2vec 模型(Skip-gram + 负采样)。

    核心假设:经常出现在相似上下文中的词,意思相近。

    任务:用中间的词,预测它周围的词。例如窗口为 2 时:
        the  quick  [brown]  fox  jumps     -> 用 brown 分别预测 the、quick、fox、jumps

    完整的做法要在几万个词中做一次 softmax,太慢。
    负采样把它变成简单的二分类:(brown, fox) 是真的相邻,(brown, 随机词) 是假的。

我们并不关心预测得准不准,只是借这个任务学到词向量。
模型只有两张向量表,没有任何网络层。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Word2Vec(nn.Module):
    def __init__(self, num_words, dim=100):
        super().__init__()
        self.center = nn.Embedding(num_words, dim)   # 作为 "中心词" 时的向量,最后使用的就是它
        self.context = nn.Embedding(num_words, dim)  # 作为 "上下文词" 时的向量,只在训练时使用
        nn.init.normal_(self.center.weight, std=0.02)
        nn.init.zeros_(self.context.weight)

    def forward(self, center, positive, negatives):
        """返回损失。center、positive:[B];negatives:[B, 负样本数]。"""
        c = self.center(center)                                                      # [B, D]
        pos_score = (c * self.context(positive)).sum(dim=1)                          # [B]
        neg_score = torch.bmm(self.context(negatives), c.unsqueeze(2)).squeeze(2)    # [B, 负样本数]
        # 希望真正相邻的一对分数高,随机抽的一对分数低
        return -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(dim=1)).mean()

    def word_vectors(self):
        """所有词的向量,长度为 1,这样点积就是余弦相似度。[词数, D]"""
        return F.normalize(self.center.weight, dim=1)
