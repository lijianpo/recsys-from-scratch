"""第 2 步:定义 NGCF(Neural Graph Collaborative Filtering)图召回模型。

    用户和电影组成一张图,喜欢就连一条边。每一层让每个节点吸收邻居的信息:

    新向量 = LeakyReLU( W1 @ (自己 + 邻居加权和) + W2 @ (邻居加权和 * 自己) )

    第一部分:汇总邻居的信息
    第二部分:逐位相乘,邻居和自己越像的部分,传递得越多
    最后把各层的向量拼接起来

矩阵分解中,用户向量只能通过损失函数间接受到行为的影响;NGCF 直接把 "谁喜欢了什么" 写进了向量的计算过程。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_graph(pairs, num_users, num_movies):
    """把 (用户, 电影) 记录变成图。用户和电影都是节点,喜欢就连一条边。

    返回稀疏矩阵 [节点数, 节点数],节点数 = 用户数 + 电影数,前面是用户,后面是电影。
    边的权重 = 1 / sqrt(两端节点的边数之积),避免热门电影和活跃用户的影响过大。
    """
    users, movies = pairs[:, 0], pairs[:, 1] + num_users
    row, col = torch.cat([users, movies]), torch.cat([movies, users])  # 两个方向都要有
    size = num_users + num_movies
    degree = torch.bincount(row, minlength=size).float()               # 每个节点有几条边
    weight = 1 / torch.sqrt(degree[row] * degree[col])
    return torch.sparse_coo_tensor(torch.stack([row, col]), weight, (size, size),
                                   check_invariants=True).coalesce()


class NGCF(nn.Module):
    def __init__(self, graph, num_users, num_movies, dim=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.graph, self.dropout = graph, dropout
        self.num_users, self.num_movies = num_users, num_movies
        self.table = nn.Embedding(num_users + num_movies, dim)  # 所有节点第 0 层的向量
        nn.init.normal_(self.table.weight, std=0.1)
        self.w1 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])
        self.w2 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])

    def forward(self):
        """返回所有用户的向量 [用户数, 4D] 和所有电影的向量 [电影数, 4D]。"""
        x = self.table.weight                                     # [节点数, D]
        layers = [x]
        for w1, w2 in zip(self.w1, self.w2):
            neighbor = torch.sparse.mm(self.graph, x)             # 邻居的加权和 [节点数, D]
            x = F.leaky_relu(w1(x + neighbor) + w2(neighbor * x), 0.2)
            x = F.dropout(x, self.dropout, self.training)
            layers.append(F.normalize(x, dim=1))
        x = torch.cat(layers, dim=1)                              # 各层拼接 [节点数, 4D]
        return x.split([self.num_users, self.num_movies])
