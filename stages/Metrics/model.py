"""每个指标只回答一个问题。输入为一维标签、预测分数，或已经排好序的电影编号。"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score


def gauc(user, label, score):
    """只在同一用户内比较正负样本。跳过只有一种标签的用户，按样本量加权。"""
    rows = pd.DataFrame({"user": user, "label": label, "score": score})
    groups = rows.groupby("user")
    n = groups.size()  # [用户数]
    pos = groups.label.sum()  # [用户数]
    neg = n - pos
    # AUC 等于正负对中正样本排得更高的比例。并列用平均名次，计半分。
    ranks = groups.score.rank(method="average")  # [N]
    rank_sum = (ranks * rows.label).groupby(rows.user).sum()  # [用户数]
    valid = (pos > 0) & (neg > 0)
    if not valid.any():
        return float("nan")
    auc = (rank_sum - pos * (pos + 1) / 2) / (pos * neg)  # [用户数]
    return np.average(auc[valid], weights=n[valid])


def binary_metrics(user, label, logits):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, label)
    return {
        "AUC": roc_auc_score(label, logits),
        "GAUC": gauc(user, label, logits),
        "LogLoss": loss.item(),
    }


def topk_metrics(items, target, catalog_size):
    """每人一个目标，items 形状 [B, K]。未命中的用户也计入分母。"""
    k = items.size(1)
    hit = items == target[:, None]  # [B, K]
    discount = 1 / torch.log2(torch.arange(k) + 2)  # [K]
    return {
        f"Recall@{k}": hit.any(1).float().mean().item(),
        f"NDCG@{k}": (hit * discount).sum(1).mean().item(),
        "覆盖率": items[items >= 0].unique().numel() / catalog_size,
    }


def diversity(genres):
    """同一列表内，两两电影的平均余弦距离。genres 为 [B, K, 类型数]。"""
    k = genres.size(1)
    if k < 2:
        return 0.0
    vectors = torch.nn.functional.normalize(genres, dim=-1)  # [B, K, 类型数]
    similarity = vectors @ vectors.transpose(1, 2)  # [B, K, K]
    upper = torch.triu_indices(k, k, offset=1)  # [2, 电影对数]
    return (1 - similarity[:, upper[0], upper[1]]).mean().item()


def display(metrics):
    """只在打印时四舍五入，做对照实验时保留原始精度。"""
    return "  ".join(f"{name} {value:.4f}" for name, value in metrics.items())
