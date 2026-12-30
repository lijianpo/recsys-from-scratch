"""第 2 步:ItemCF(基于物品的协同过滤)。

    统计哪些电影经常被同一批人喜欢 -> 推荐和你最近喜欢的电影相似的电影

没有神经网络,也没有需要训练的参数,全部是统计。
注意 "相似" 和电影内容无关,只看喜欢它们的人是否重合。
"""
import torch


def likes_matrix(pairs, num_users, num_movies):
    """把 (用户, 电影) 记录变成表格 [用户数, 电影数],喜欢过的位置是 1,其余是 0。"""
    matrix = torch.zeros(num_users, num_movies)
    matrix[pairs[:, 0], pairs[:, 1]] = 1
    return matrix


def recent_matrix(pairs, num_users, num_movies, recent):
    """和 likes_matrix 相同,但每个用户只保留最近喜欢的 recent 部。pairs 必须按时间排序。"""
    history = {}
    for user, movie in pairs.tolist():
        history.setdefault(user, []).append(movie)
    matrix = torch.zeros(num_users, num_movies)
    for user, movies in history.items():
        matrix[user, movies[-recent:]] = 1
    return matrix


def movie_similarity(likes):
    """两部电影的相似度 = 同时喜欢两部的人数 / sqrt(喜欢甲的人数 x 喜欢乙的人数)。

    除以后面这一项,是为了避免 "热门电影和谁都像"。likes:[用户数, 电影数]
    """
    common = likes.T @ likes                                  # 同时喜欢两部的人数 [电影数, 电影数]
    count = likes.sum(dim=0).clamp(min=1)                     # 喜欢每部电影的人数 [电影数]
    similarity = common / torch.sqrt(count.unsqueeze(1) * count)
    return similarity.fill_diagonal_(0)                       # 不推荐它自己
