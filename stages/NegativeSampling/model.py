"""同一个 YoutubeDNN 用户塔，比较四种负样本来源。"""

import torch
from torch.nn import functional as F

from YoutubeDNN.model import YoutubeDNN
from stages.common.data import training_likes
from stages.common.sequences import training_windows

METHODS = ["uniform", "popular", "in_batch", "hard"]


def build_model(data):
    # 用户 ID 留给精排。双塔只读性别、年龄、职业和最近喜欢的电影。
    return YoutubeDNN(data.sizes[1:4], data.n_movies, dim=32)


def sample_loss(model, user_vec, targets, liked, popularity, method, count=128):
    """每个用户一个正样本，同一批用户共享候选负样本。"""
    if method not in METHODS:
        raise ValueError(f"未知负采样方法 {method}")
    if method == "in_batch":
        unique = targets.unique()
        candidates = unique[torch.randperm(len(unique))[:count]]  # [候选数]
    elif method == "popular":
        candidates = torch.multinomial(popularity**0.75, count, replacement=False)  # [候选数]
    else:
        pool = count * 4 if method == "hard" else count
        candidates = torch.randperm(len(popularity))[:pool]  # [候选数]

    # MovieLens 行号从 0 开始，YoutubeDNN 的 0 是填充符，查表时加 1。
    pos = (user_vec * model.movie_vector(targets + 1)).sum(1, keepdim=True)  # [B, 1]
    neg = user_vec @ model.movie_vector(candidates + 1).T  # [B, 候选数]
    # 屏蔽训练段里该用户的所有正样本，包含当前目标。不能查看验证和测试标签。
    neg = neg.masked_fill(liked[:, candidates], -torch.inf)
    if method == "hard":
        neg = neg.topk(min(count, neg.size(1))).values  # [B, 负样本数]
    logits = torch.cat([pos, neg], dim=1) / 0.1  # [B, 1 + 负样本数]
    return F.cross_entropy(logits, torch.zeros(len(targets), dtype=torch.long))


def train_tower(data, method="uniform", epochs=6):
    users, history, targets = training_windows(data, per_user=48)  # [N]，[N, L]，[N]
    likes = training_likes(data).bool()  # [用户数, 电影数]
    popularity = likes.sum(0).float()  # [电影数]
    model = build_model(data)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    order = torch.Generator().manual_seed(42)
    for epoch in range(epochs):
        total = 0
        for ids in torch.randperm(len(users), generator=order).split(512):
            user = users[ids]
            vector = model.user_vector(data.user_x[user, 1:], history[ids] + 1)  # [B, D]
            loss = sample_loss(model, vector, targets[ids], likes[user], popularity, method)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        print(f"{method} 第 {epoch + 1} 轮  训练损失 {total / len(users):.4f}")
    return model.eval()


@torch.no_grad()
def tower_scores(model, data, q):
    query = model.user_vector(data.user_x[q.user, 1:], q.history + 1)  # [B, D]
    movies = model.movie_vector(torch.arange(data.n_movies) + 1)  # [电影数, D]
    return (query @ movies.T).masked_fill(q.seen, -torch.inf)  # [B, 电影数]
