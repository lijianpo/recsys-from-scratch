"""第 2 步:定义重排方法 SSD(Sliding Spectrum Decomposition,滑动频谱分解)。

信息流很长,用户只记得最近看过的几条,所以只要求 "一个窗口之内" 不重复:
    得分 = 精排分数 + gamma x 新鲜程度
新鲜程度 = 候选的类型向量,去掉 "窗口内的电影能表示的部分" 后剩下的长度。
    类型都在窗口里出现过 -> 剩下 0;全新的类型 -> 剩下 1

和 DPP 的区别:DPP 和前面所有电影比较,列表长了以后每个类型都出现过,就分不出好坏了。
"""
import torch


def novelty(genre, window):
    """每个候选的新鲜程度。genre:[B, N, 18],window:窗口内电影的类型向量列表,每个 [B, 18]。"""
    basis = []  # 互相垂直的单位向量,表示窗口内出现过的方向
    rest = genre
    for vector in window:
        # 1. 去掉和已有方向重复的部分,再把长度变成 1(Gram-Schmidt 正交化)
        for b in basis:
            vector = vector - (vector * b).sum(dim=1, keepdim=True) * b
        length = vector.norm(dim=1, keepdim=True)
        # 剩余长度约等于 0,说明没有带来新方向,用零向量代替
        b = torch.where(length > 1e-4, vector / length.clamp(min=1e-4), 0.0)  # [B, 18]
        basis.append(b)
        # 2. 从所有候选中去掉这个方向的部分
        rest = rest - (rest @ b.unsqueeze(2)) * b.unsqueeze(1)                # [B, N, 18]
    return rest.norm(dim=2)                                                   # [B, N]


def ssd(score, genre, k, gamma, window_size=5):
    """score:精排分数 [B, N]。返回选出的 k 部电影在候选中的位置 [B, k]。

    window_size=5:新选的电影和它前面的 4 部比较。
    """
    users = torch.arange(len(score))
    selected = torch.zeros_like(score, dtype=torch.bool)
    result, vectors = [], []
    for _ in range(k):
        window = vectors[-(window_size - 1):]      # 最近选的几部
        value = score + gamma * novelty(genre, window)
        value[selected] = -float("inf")            # 选过的不能再选
        best = value.argmax(dim=1)                 # [B]
        result.append(best)
        vectors.append(genre[users, best])
        selected[users, best] = True
    return torch.stack(result, dim=1)
