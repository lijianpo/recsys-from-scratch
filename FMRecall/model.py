"""第 2 步:FM 召回模型。

精排中的 FM:把用户和电影的所有特征放在一起,两两点积再求和。
召回时把这些组合分成三类:
    1. 用户特征 x 用户特征:对同一个用户,所有电影都一样,不影响排序,去掉
    2. 电影特征 x 电影特征:只和电影有关,可以提前算好,当作电影的偏置
    3. 用户特征 x 电影特征 = (用户特征向量之和) · (电影特征向量之和)
所以 FM 可以拆成双塔:

    用户向量 = [用户特征向量之和, 1]
    电影向量 = [电影特征向量之和, 电影自己的偏置]
"""
import torch
import torch.nn as nn


class FMRecall(nn.Module):
    def __init__(self, user_x, movie_x, dim=64):
        super().__init__()
        user_sizes = (user_x.max(dim=0).values + 1).tolist()    # 每个特征的取值个数
        movie_sizes = (movie_x.max(dim=0).values + 1).tolist()
        self.user_tables = nn.ModuleList([nn.Embedding(size, dim) for size in user_sizes])
        self.movie_tables = nn.ModuleList([nn.Embedding(size, dim) for size in movie_sizes])
        self.movie_linear = nn.ModuleList([nn.Embedding(size, 1) for size in movie_sizes])  # 一次项
        for table in [*self.user_tables, *self.movie_tables, *self.movie_linear]:
            nn.init.normal_(table.weight, std=0.01)

    def user_vector(self, x):
        """x:[B, 用户特征数],返回 [B, D + 1]。"""
        total = sum(table(x[:, i]) for i, table in enumerate(self.user_tables))    # [B, D]
        return torch.cat([total, torch.ones(len(x), 1)], dim=1)                    # 最后补一个 1

    def movie_vector(self, x):
        """x:[B, 电影特征数],返回 [B, D + 1]。"""
        v = torch.stack([table(x[:, i]) for i, table in enumerate(self.movie_tables)], dim=1)  # [B, 特征数, D]
        total = v.sum(dim=1)                                                       # [B, D]
        # 电影特征之间的两两点积之和 = (和的平方 - 平方的和) / 2
        cross = (total ** 2 - (v ** 2).sum(dim=1)).sum(dim=1, keepdim=True) / 2    # [B, 1]
        linear = sum(table(x[:, i]) for i, table in enumerate(self.movie_linear))  # [B, 1]
        return torch.cat([total, cross + linear], dim=1)
