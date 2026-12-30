"""用两个 DeepFM 分别估计喜欢和非常喜欢，融合成一个排序分。"""

import numpy as np
import pandas as pd
import torch

from DeepFM.model import DeepFM
from stages.common.ranking import fit, predict


def examples(data, rows):
    x, like = data.examples(rows)  # [N, 6]，[N]
    love = torch.tensor(rows.rating.to_numpy() == 5, dtype=torch.float32)  # [N]
    return x, like, love


def fit_rankers(data):
    x, like, love = examples(data, data.train)
    vx, valid_like, valid_love = examples(data, data.valid)
    print("预测评分至少 4 分")
    first = fit(DeepFM(data.sizes), (x, like), (vx, valid_like))
    print("只在喜欢的样本里预测 5 分")
    second = fit(
        DeepFM(data.sizes),
        (x[like.bool()], love[like.bool()]),
        (vx[valid_like.bool()], valid_love[valid_like.bool()]),
    )
    return {"like": first, "conditional": second}


class Rankers:
    def __init__(self, sizes, weights):
        self.like = DeepFM(sizes)
        self.like.load_state_dict(weights["like"])
        self.conditional = DeepFM(sizes)
        self.conditional.load_state_dict(weights["conditional"])

    def probabilities(self, x):
        like = predict(self.like, x).sigmoid()  # [N]
        # 5 分必然也满足 >= 4 分。相乘后，love 不会大于 like。
        love = like * predict(self.conditional, x).sigmoid()  # [N]
        return like, love


def combine(like, love, weight):
    return (1 - weight) * like + weight * love


def ndcg(user, gain, score, k=10):
    """在每个用户实际评过的电影里排序。收益为零的用户不参与平均。"""
    table = pd.DataFrame({"user": user, "gain": gain, "score": score})

    def dcg(column):
        rank = table.groupby("user")[column].rank(method="first", ascending=False)  # [N]
        value = table.gain * (rank <= k) / np.log2(rank + 1)
        return value.groupby(table.user).sum()  # [用户数]

    ideal = dcg("gain")
    return (dcg("score") / ideal[ideal > 0]).mean()


def evaluate_weights(data, rows, models):
    x, like, love = examples(data, rows)
    p_like, p_love = models.probabilities(x)  # [N]，[N]
    # 预先约定业务收益，4 分算 1，5 分算 2。比较排序权重时收益定义保持不变。
    results = {}
    for weight in [0, 0.25, 0.5, 0.75, 1]:
        scores = combine(p_like, p_love, weight)  # [N]
        results[weight] = ndcg(x[:, 0], like + love, scores)
        print(f"非常喜欢权重 {weight:.2f}  NDCG@10 {results[weight]:.4f}")
    return results
