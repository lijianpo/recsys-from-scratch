"""第 2 步:定义 PinSage 图召回模型。

    电影 -> 找出最重要的 10 个邻居 -> 汇总邻居的向量,和自己的向量拼接 -> 新的电影向量(做两层)

和 LightGCN 的区别:
    1. LightGCN 每次在整张图上传播;PinSage 每个节点只看少数重要的邻居,所以能用在几十亿节点的图上
    2. PinSage 学的是 "怎样汇总邻居" 的网络,新电影只要有特征和邻居,也能算出向量
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def find_neighbors(likes, num_neighbors):
    """为每部电影找出最重要的邻居,返回邻居编号和权重,都是 [电影数, 邻居数]。

    想象从一部电影出发:随机走到一个喜欢它的人,再随机走到这个人喜欢的另一部电影。
    最容易走到的那些电影,就是最重要的邻居。论文用真实的随机游走来统计次数,
    这里数据小,直接用矩阵乘法算出准确的概率。likes:[用户数, 电影数]
    """
    to_user = likes.T / likes.sum(dim=0).clamp(min=1).unsqueeze(1)  # 电影 -> 用户 的概率 [电影数, 用户数]
    to_movie = likes / likes.sum(dim=1, keepdim=True).clamp(min=1)  # 用户 -> 电影 的概率 [用户数, 电影数]
    visit = (to_user @ to_movie).fill_diagonal_(0)                  # 走到每部电影的概率 [电影数, 电影数]
    weight, neighbor = visit.topk(num_neighbors, dim=1)
    return neighbor, weight / weight.sum(dim=1, keepdim=True).clamp(min=1e-9)


class PinSage(nn.Module):
    def __init__(self, movie_x, neighbor, weight, dim=64, num_layers=2):
        super().__init__()
        self.register_buffer("movie_x", movie_x)    # 电影特征 [电影数, 2]
        self.register_buffer("neighbor", neighbor)  # 邻居编号 [电影数, 10]
        self.register_buffer("weight", weight)      # 邻居权重 [电影数, 10]
        sizes = (movie_x.max(dim=0).values + 1).tolist()
        self.tables = nn.ModuleList([nn.Embedding(size, dim) for size in sizes])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.1)
        self.layers = nn.ModuleList([nn.Linear(dim * 2, dim) for _ in range(num_layers)])
        self.output = nn.Linear(dim, dim)

    def movie_vectors(self):
        """所有电影的向量,长度为 1,这样点积就是余弦相似度。[电影数, D]"""
        x = sum(table(self.movie_x[:, i]) for i, table in enumerate(self.tables))  # 初始向量 [电影数, D]
        for layer in self.layers:
            # 邻居越重要,权重越大:[电影数, 10, 1] * [电影数, 10, D] -> 求和 -> [电影数, D]
            neighbors = (self.weight.unsqueeze(2) * x[self.neighbor]).sum(dim=1)
            x = F.relu(layer(torch.cat([x, neighbors], dim=1)))
            x = F.normalize(x, dim=1)
        return F.normalize(self.output(x), dim=1)
