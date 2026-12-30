"""新用户没有可用的 ID 向量，新电影没有点击统计。用类型作为共同语言。"""

import torch
import torch.nn.functional as F


def estimate_popularity(data):
    # 固定留出 1/5 用户和 1/5 电影，完全不使用他们的训练评分。
    train = data.train
    known = train[(train.user % 5 != 0) & (train.movie % 5 != 0) & (train.rating >= 4)]
    counts = torch.bincount(torch.tensor(known.movie.to_numpy()), minlength=data.n_movies)
    return counts.float().log1p() / counts.max().float().log1p()  # [电影数]


def recommend(genres, popularity, history, blocked, k, weight):
    """history 为 [B, L]，只使用用户提供的 L 部电影。空历史回退到热门。"""
    movie_vectors = F.normalize(genres, dim=1)  # [电影数, 类型数]
    vectors = movie_vectors[history.clamp(min=0)]  # [B, L, 类型数]
    profile = (vectors * (history >= 0).unsqueeze(-1)).sum(1)  # [B, 类型数]
    similarity = F.normalize(profile, dim=1) @ movie_vectors.T  # [B, 电影数]
    scores = weight * similarity + (1 - weight) * popularity
    return scores.masked_fill(blocked, -torch.inf).topk(k).indices  # [B, k]
