"""第 2 步:定义重排方法 MMR(Maximal Marginal Relevance)。

每次选一部电影放到列表末尾,选的时候同时考虑两点:
    得分 = λ x 精排分数 - (1 - λ) x 和已选电影的最大相似度
           ^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
           用户喜不喜欢     和前面选过的重复不重复

λ = 1 时就是精排的顺序;λ 越小,列表越多样。没有需要训练的参数。
"""
import torch


def mmr(score, genre, k, lam):
    """score:精排分数 [B, N],genre:类型向量 [B, N, 18]。B 是用户数,N 是候选数。

    返回选出的 k 部电影在候选中的位置 [B, k]。
    """
    users = torch.arange(len(score))
    similarity = genre @ genre.transpose(1, 2)     # 候选两两之间的相似度 [B, N, N]
    max_similarity = torch.zeros_like(score)       # 每个候选和已选电影的最大相似度 [B, N]
    selected = torch.zeros_like(score, dtype=torch.bool)  # 是否已经选过 [B, N]
    result = []
    for _ in range(k):
        value = lam * score - (1 - lam) * max_similarity
        value[selected] = -float("inf")            # 选过的不能再选
        best = value.argmax(dim=1)                 # 每个用户选一部 [B]
        result.append(best)
        selected[users, best] = True
        # 多了一部已选电影,更新最大相似度
        max_similarity = torch.maximum(max_similarity, similarity[users, best])
    return torch.stack(result, dim=1)


def rule(score, genre, k, max_similarity=0.5):
    """对照:规则打散。相邻两部电影的相似度不能超过 0.5,在满足规则的电影中选分数最高的。"""
    users = torch.arange(len(score))
    similarity = genre @ genre.transpose(1, 2)     # [B, N, N]
    selected = torch.zeros_like(score, dtype=torch.bool)
    result = []
    for _ in range(k):
        value = score.clone()
        if result:
            too_similar = similarity[users, result[-1]] > max_similarity
            value[too_similar] -= 1                # 违反规则的排到后面;都违反时仍选分数最高的
        value[selected] = -float("inf")
        best = value.argmax(dim=1)
        result.append(best)
        selected[users, best] = True
    return torch.stack(result, dim=1)
