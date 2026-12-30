"""第 2 步:ALS 矩阵分解(交替最小二乘),用于隐式反馈。

    用户向量 [D] 和电影向量 [D] 的点积 ≈ 1(喜欢过)或 0(没有记录)

两个关键想法:
    1. 置信度:"喜欢过" 很确定,权重大;"没有记录" 可能只是没看过,权重小
    2. 交替求解:固定电影向量时,每个用户的最优向量可以直接用公式算出来;反过来也一样
"""
import torch


def likes_matrix(pairs, num_users, num_movies):
    """把 (用户, 电影) 记录变成表格 [用户数, 电影数],喜欢过的位置是 1,其余是 0。"""
    matrix = torch.zeros(num_users, num_movies)
    matrix[pairs[:, 0], pairs[:, 1]] = 1
    return matrix


def solve(fixed, likes, alpha, reg):
    """固定一边的向量,用公式算出另一边的最优向量。

    fixed:固定的向量 [M, D];likes:[N, M],第 n 行是第 n 个对象喜欢了谁。返回 [N, D]。
    喜欢过的权重是 1 + alpha,没有记录的权重是 1。
    """
    dim = fixed.shape[1]
    # 先假设所有权重都是 1,这部分对每个对象都相同,只算一次
    base = fixed.T @ fixed + reg * torch.eye(dim)           # [D, D]
    result = torch.zeros(len(likes), dim)
    for n, row in enumerate(likes):
        x = fixed[row > 0]                                  # 喜欢过的那些向量 [喜欢的个数, D]
        a = base + alpha * x.T @ x                          # 再补上喜欢过的部分多出来的权重
        b = (1 + alpha) * x.sum(dim=0)                      # [D]
        result[n] = torch.linalg.solve(a, b)                # 解方程 a @ 向量 = b
    return result
