"""第 2 步:定义重排方法 DPP(Determinantal Point Process,行列式点过程)。

把每部电影看成一个向量:长度表示质量(精排分数),方向表示内容(类型)。
一组电影的好坏 = 这些向量张成的 "体积" = 矩阵 L 的行列式
    L[i][j] = 质量 i x 相似度(i, j) x 质量 j
质量高 -> 向量长 -> 体积大;内容相似 -> 方向接近 -> 体积小。所以体积同时考虑了质量和多样性。

找体积最大的组合太慢,所以用贪心:每次加入一部让体积增加最多的电影。
"""
import torch


def make_kernel(score, genre, theta, alpha=0.9):
    """构造矩阵 L:[B, N, N]。theta 越大越看重精排分数,越小越多样。"""
    n = score.shape[1]
    quality = torch.exp(theta * score)             # [B, N]
    similarity = genre @ genre.transpose(1, 2)     # [B, N, N]
    # 类型完全相同的两部电影会让体积变成 0,所以把不同电影之间的相似度都打 9 折
    similarity = alpha * similarity + (1 - alpha) * torch.eye(n)
    return quality.unsqueeze(2) * similarity * quality.unsqueeze(1)


def dpp(kernel, k):
    """快速贪心算法。kernel:[B, N, N]。返回选出的 k 部电影在候选中的位置 [B, k]。

    直接算行列式很慢。这里每一步只更新 gain[i]:加入候选 i 后,体积(的平方)变成原来的几倍。
    几何含义:gain 是候选向量去掉 "已选电影能表示的部分" 后,剩余长度的平方。
    """
    batch, n, _ = kernel.shape
    users = torch.arange(batch)
    gain = kernel.diagonal(dim1=1, dim2=2).clone()  # 还没选电影时,就是向量长度的平方 [B, N]
    parts = torch.zeros(batch, n, 0)                # 每个候选在已选方向上的分量 [B, N, 已选数]
    selected = torch.zeros(batch, n, dtype=torch.bool)
    result = []
    for _ in range(k):
        best = gain.masked_fill(selected, -float("inf")).argmax(dim=1)  # [B]
        result.append(best)
        selected[users, best] = True
        # 每个候选在新方向上的分量 [B, N]
        overlap = (parts @ parts[users, best].unsqueeze(2)).squeeze(2)  # 之前的方向已经算过的部分
        part = (kernel[users, best] - overlap) / gain[users, best].sqrt().unsqueeze(1)
        parts = torch.cat([parts, part.unsqueeze(2)], dim=2)
        gain = (gain - part ** 2).clamp(min=1e-10)  # 去掉新方向的分量,避免误差产生负数
    return torch.stack(result, dim=1)


def slow_dpp(kernel, k):
    """慢的版本:按定义直接计算行列式。只处理一个用户,kernel:[N, N]。用来检查快速算法。"""
    result = []
    for _ in range(k):
        volumes = [-float("inf") if i in result
                   else torch.logdet(kernel[result + [i]][:, result + [i]]).item()
                   for i in range(len(kernel))]
        result.append(max(range(len(kernel)), key=lambda i: volumes[i]))
    return result
