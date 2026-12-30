"""从训练段的高分记录构造“历史 → 下一部电影”。"""

import numpy as np
import torch


def training_windows(data, length=20, per_user=24):
    """每人最多取最近 per_user 个目标，避免少数活跃用户占掉大多数样本。"""
    likes = data.train[data.train.rating >= 4]
    windows, users = [], []
    for user, events in likes.groupby("user"):
        movies = events.movie.to_numpy()  # [n] 该用户喜欢过的 n 部电影
        if len(movies) < 2:
            continue
        # 每行的最后一列是目标。前面不足 length 部时在左侧补 -1。
        padded = np.pad(movies, (length - 1, 0), constant_values=-1)  # [n + L - 1]
        group = np.lib.stride_tricks.sliding_window_view(padded, length + 1)  # [n - 1, L + 1]
        group = group[-per_user:]
        windows.append(group)
        users.extend([user] * len(group))
    rows = torch.tensor(np.concatenate(windows))  # [N, L + 1]
    return torch.tensor(users), rows[:, :-1], rows[:, -1]  # [N]，[N, L]，[N]
