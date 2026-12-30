"""第 2 步:UserCF(基于用户的协同过滤)。

    找到和你口味相似的人 -> 把他们喜欢、而你没看过的电影推荐给你

没有神经网络,也没有需要训练的参数,全部是统计。
"""
import torch


def likes_matrix(pairs, num_users, num_movies):
    """把 (用户, 电影) 记录变成表格 [用户数, 电影数],喜欢过的位置是 1,其余是 0。"""
    matrix = torch.zeros(num_users, num_movies)
    matrix[pairs[:, 0], pairs[:, 1]] = 1
    return matrix


def user_similarity(likes):
    """两个用户的相似度 = 共同喜欢的电影数 / sqrt(甲喜欢的电影数 x 乙喜欢的电影数)。

    除以后面这一项,是为了避免 "看得多的人和谁都像"。likes:[用户数, 电影数]
    """
    common = likes @ likes.T                                  # 共同喜欢的电影数 [用户数, 用户数]
    count = likes.sum(dim=1).clamp(min=1)                     # 每个用户喜欢的电影数 [用户数]
    similarity = common / torch.sqrt(count.unsqueeze(1) * count)
    return similarity.fill_diagonal_(0)                       # 自己不算自己的邻居


def recommend(similarity, likes, num_neighbors):
    """电影的分数 = 最相似的若干个用户中,喜欢它的人的相似度之和。返回 [用户数, 电影数]。"""
    value, neighbor = similarity.topk(num_neighbors, dim=1)   # [用户数, 邻居数]
    weight = torch.zeros_like(similarity).scatter(1, neighbor, value)  # 不是邻居的权重为 0
    return weight @ likes
