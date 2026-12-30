"""第 2 步:定义 ComiRec(Controllable Multi-Interest Framework)多兴趣召回模型。

    历史 50 部 -> 自注意力(4 组权重)-> 4 个兴趣向量
    召回:每个兴趣各自找电影 -> 合并时兼顾 "准确" 和 "多样"(见 diversify)

和 MIND 的区别:
    1. 用自注意力提取多个兴趣,比动态路由简单,不需要反复迭代(论文中叫 ComiRec-SA)
    2. 训练时只选和目标电影最像的那一个兴趣,而不是加权求和
    3. 合并结果时可以控制多样性,避免推荐的全是同一类电影
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ComiRec(nn.Module):
    def __init__(self, num_movies, history_len, dim=64, num_interests=4):
        super().__init__()
        # 电影向量表。历史中的电影和候选电影共用。编号 0 是填充,向量固定为全 0
        self.movie_table = nn.Embedding(num_movies + 1, dim, padding_idx=0)
        nn.init.normal_(self.movie_table.weight, std=0.02)
        self.movie_table.weight.data[0] = 0
        # 位置向量:让模型知道每部电影是多久以前看的
        self.position = nn.Parameter(torch.randn(history_len, dim) * 0.02)
        # 注意力网络:每部历史电影输出 4 个分数,分别对应 4 个兴趣
        self.attention = nn.Sequential(nn.Linear(dim, dim * 4), nn.Tanh(),
                                       nn.Linear(dim * 4, num_interests))

    def user_vector(self, history):
        """返回多个用户向量 [B, 4, D],B 是 batch 大小。"""
        x = self.movie_table(history)                              # [B, 50, D]
        score = self.attention(x + self.position)                  # [B, 50, 4]
        score = score.masked_fill((history == 0).unsqueeze(2), -1e9)  # 不看填充
        weight = torch.softmax(score, dim=1)                       # 每个兴趣的权重和为 1
        interest = torch.bmm(weight.transpose(1, 2), x)            # [B, 4, D]
        return F.normalize(interest, dim=2)

    def movie_vector(self, movie):
        """候选电影的向量,长度为 1,这样点积就是余弦相似度。线上可以提前算好存起来。"""
        return F.normalize(self.movie_table(movie), dim=-1)


def diversify(scores, genre, k, diversity_weight, num_candidates=200):
    """合并结果时兼顾准确和多样,返回每个用户的 k 部电影 [B, k]。

    scores:[B, 电影数 + 1],每部电影的相似度;genre:[电影数 + 1],每部电影的类型。
    贪心算法,每次选一部总分最高的:
        总分 = 相似度 + diversity_weight * 已选电影中和它类型不同的比例
    """
    score, candidate = scores.topk(num_candidates, dim=1)            # 先取最像的 200 部 [B, 200]
    candidate_genre = genre[candidate]                               # [B, 200]
    different = torch.zeros_like(score)                              # 已选的电影中,有几部类型不同
    rows = torch.arange(len(scores))
    chosen = []
    for step in range(k):
        total = score + diversity_weight * different / max(step, 1)  # [B, 200]
        best = total.argmax(dim=1)                                   # 每个用户选一部 [B]
        chosen.append(candidate[rows, best])
        different += candidate_genre != candidate_genre[rows, best].unsqueeze(1)
        score[rows, best] = -float("inf")                            # 选过的不再选
    return torch.stack(chosen, dim=1)
