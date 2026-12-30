"""第 2 步:Swing 召回。

    ItemCF:甲、乙两人都喜欢电影 i 和 j,就给 (i, j) 加分,每个人的贡献差不多
    Swing: 如果甲、乙两人的共同爱好很少,却都喜欢 i 和 j,说明 i 和 j 的关系更特别,多加分;
           如果甲、乙本来就什么都喜欢,说明不了什么,少加分

用户甲、乙和两部电影 i、j 组成一个像秋千(swing)的结构,名字由此而来。
"""
import torch

ALPHA = 1.0  # 平滑项,避免共同爱好很少时权重过大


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


def swing_similarity(likes):
    """相似度(i, j) = 对所有同时喜欢 i 和 j 的用户对 (u, v) 求和:

        w_u x w_v / (ALPHA + u 和 v 共同喜欢的电影数),其中 w_u = 1 / sqrt(u 喜欢的电影数)
    """
    num_movies = likes.shape[1]
    common = likes @ likes.T                                           # 每两个用户的共同爱好数 [用户数, 用户数]
    pair_weight = (1 / (ALPHA + common)).fill_diagonal_(0)             # 每对用户的权重,自己和自己不算
    user_weight = 1 / torch.sqrt(likes.sum(dim=1, keepdim=True).clamp(min=1))
    weighted = likes * user_weight                                     # 看得越多的人,权重越小 [用户数, 电影数]

    similarity = torch.zeros(num_movies, num_movies)
    for i in range(num_movies):
        fans = likes[:, i].nonzero().squeeze(1)                        # 喜欢电影 i 的 n 个人
        x = weighted[fans]                                             # [n, 电影数]
        # (权重 @ x) * x 再按列求和,就是对所有用户对 (u, v) 求和
        # w_u 和 w_v 各乘一次,它们已经包含在两个 x 里了
        similarity[i] = ((pair_weight[fans][:, fans] @ x) * x).sum(dim=0)  # [电影数]
    return similarity.fill_diagonal_(0)
