"""第 2 步:定义 LightGCN 图召回模型。

    第 0 层:每个用户、每部电影各有一个向量
    第 1 层:用户 = 他喜欢的电影的加权和;电影 = 喜欢它的用户的加权和
    第 2 层:再做一次,用户就能得到 "和他口味相似的人" 的信息
    第 3 层:再做一次,得到 "相似的人还喜欢什么"
    最后:4 层的向量取平均

它是 NGCF 的简化版:去掉了每层的参数矩阵和激活函数,只保留 "邻居加权求和",反而更快更好。
唯一的参数就是第 0 层的向量。
"""
import torch
import torch.nn as nn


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


class LightGCN(nn.Module):
    def __init__(self, graph, num_users, num_movies, dim=64, num_layers=3):
        super().__init__()
        self.graph, self.num_layers = graph, num_layers
        self.num_users, self.num_movies = num_users, num_movies
        self.table = nn.Embedding(num_users + num_movies, dim)  # 所有节点第 0 层的向量
        nn.init.normal_(self.table.weight, std=0.1)

    def forward(self):
        """返回所有用户的向量 [用户数, D] 和所有电影的向量 [电影数, D]。"""
        x = self.table.weight                            # [节点数, D]
        layers = [x]
        for _ in range(self.num_layers):
            x = torch.sparse.mm(self.graph, x)           # 每个节点 = 邻居的加权和
            layers.append(x)
        x = torch.stack(layers).mean(dim=0)              # 各层取平均 [节点数, D]
        return x.split([self.num_users, self.num_movies])
