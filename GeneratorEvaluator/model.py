"""第 2 步:定义 "生成器 + 评估器" 两阶段重排。

    生成器:快速产生很多种不同的排法(可以粗糙,但要多样)
    评估器:看完整个列表,预测每部电影会不会被点击,加起来就是这个列表的得分
    最后选得分最高的列表

为什么不直接排序:每部电影的点击概率取决于它前面是什么。顺序一变,概率也跟着变,
所以 "先打分再排序" 得到的列表,和打分时看到的列表已经不是同一个了。评估器看到的就是最终的列表。
"""
import torch
import torch.nn as nn

from data import LIST_SIZE, TOP_K


class Evaluator(nn.Module):
    """评估器:双向 GRU 读整个列表,预测每个位置的点击概率。"""

    def __init__(self, input_dim, dim=64):
        super().__init__()
        self.input = nn.Linear(input_dim, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True, bidirectional=True)
        # 电影自己的向量 dim + 前后文 2 * dim
        self.output = nn.Sequential(nn.Linear(dim * 3, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x):
        """x:[B, 20, 特征数],按要评估的顺序排列。返回每个位置的点击分数(sigmoid 之前)[B, 20]。"""
        x = torch.relu(self.input(x))                               # [B, 20, dim]
        context, _ = self.gru(x)                                    # [B, 20, 2 * dim]
        return self.output(torch.cat([x, context], dim=2)).squeeze(2)

    def list_score(self, x):
        """整个列表的得分 = 前 10 部的预测点击概率之和 [B]。"""
        return torch.sigmoid(self(x))[:, :TOP_K].sum(dim=1)


def noise_order(score, noise):
    """生成器 1:给精排分数加随机噪声再排序。score:[B, 20],返回新的顺序 [B, 20]。"""
    return (score + noise * torch.randn(score.shape)).argsort(dim=1, descending=True)


def mmr_order(score, genre, lam):
    """生成器 2:MMR,每次选 "分数高、又和已选电影不相似" 的。详细解释见 MMR 目录。"""
    lists = torch.arange(len(score))
    score = torch.sigmoid(score)
    similarity = genre @ genre.transpose(1, 2)     # [B, 20, 20]
    max_similarity = torch.zeros_like(score)
    selected = torch.zeros_like(score, dtype=torch.bool)
    order = []
    for _ in range(LIST_SIZE):
        value = lam * score - (1 - lam) * max_similarity
        value[selected] = -float("inf")
        best = value.argmax(dim=1)                 # [B]
        order.append(best)
        selected[lists, best] = True
        max_similarity = torch.maximum(max_similarity, similarity[lists, best])
    return torch.stack(order, dim=1)


def choose_best(evaluator, x, orders):
    """用评估器从多种排法中选出最好的。orders 是排法的列表,每个 [B, 20]。

    返回每个列表最好的顺序 [B, 20] 和它的预测得分 [B]。
    """
    evaluator.eval()
    with torch.no_grad():
        scores = []
        for order in orders:
            reordered = x.gather(1, order.unsqueeze(2).expand_as(x))   # 按新顺序排列特征
            scores.append(evaluator.list_score(reordered))
    scores = torch.stack(scores, dim=1)            # [B, 排法数]
    best = scores.argmax(dim=1)                    # 每个列表选得分最高的排法 [B]
    orders = torch.stack(orders, dim=1)            # [B, 排法数, 20]
    return orders[torch.arange(len(x)), best], scores.max(dim=1).values
