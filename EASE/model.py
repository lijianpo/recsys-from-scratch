"""第 2 步:EASE(Embarrassingly Shallow Autoencoder)。

    用户喜欢的电影(0/1) x 权重表 B [电影数, 电影数] = 每部电影的分数

可以看成 "会学习的 ItemCF":ItemCF 的相似度是统计出来的,EASE 的权重表是解方程得到的最优解。
目标是用其他电影还原出用户喜欢的每一部,并规定对角线为 0(不能用自己预测自己)。
"""
import torch


def likes_matrix(pairs, num_users, num_movies):
    """把 (用户, 电影) 记录变成表格 [用户数, 电影数],喜欢过的位置是 1,其余是 0。"""
    matrix = torch.zeros(num_users, num_movies)
    matrix[pairs[:, 0], pairs[:, 1]] = 1
    return matrix


def solve_weights(likes, reg):
    """直接用公式算出最优的权重表,不需要梯度下降。reg 越大,权重越保守。"""
    common = likes.T @ likes                              # 同时喜欢两部的人数 [电影数, 电影数]
    common += reg * torch.eye(len(common))                # 正则项加在对角线上
    inverse = torch.linalg.inv(common.double()).float()   # 用双精度求逆更准确
    weights = -inverse / inverse.diagonal()               # 第 j 列除以第 j 个对角线元素
    return weights.fill_diagonal_(0)
