"""构造严格早于样本时间的统计特征。用平滑控制小样本的波动。"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from LR.model import LR


def past_stats(train, samples, key):
    """按用户或电影查历史。相同时间戳的评分不能互相当作特征。"""
    events = train.assign(like=(train.rating >= 4).astype(int)).sort_values("time")
    group = events.groupby(key)
    events["count"] = group.cumcount() + 1
    events["likes"] = group.like.cumsum()
    events["last"] = events.time
    # merge_asof 为每行找到相同 key、时间严格更早的最后一行。
    left = samples[[key, "time"]].reset_index(drop=True).rename_axis("row").reset_index()
    past = pd.merge_asof(
        left.sort_values("time"),
        events[[key, "time", "count", "likes", "last"]],
        by=key,
        on="time",
        allow_exact_matches=False,
    ).sort_values("row")  # N 行，顺序与 samples 相同
    count = past["count"].fillna(0)  # [N]
    rate = (past.likes.fillna(0) + 5) / (count + 10)  # [N]
    days = (past.time - past["last"]) / 86400
    recency = np.exp(-days / 30).fillna(0)  # [N]，下一行三列拼成 [N, 3]
    return torch.tensor(np.stack([np.log1p(count), rate, recency], axis=1), dtype=torch.float32)


def examples(data, rows):
    x, y = data.examples(rows)  # [N, 6]，[N]
    user = past_stats(data.train, rows, "user")  # [N, 3]
    movie = past_stats(data.train, rows, "movie")  # [N, 3]
    return torch.cat([x.float(), user, movie], dim=1), y  # [N, 12]，[N]


class FeatureLR(nn.Module):
    def __init__(self, sizes, use_stats):
        super().__init__()
        self.base = LR(sizes)
        self.extra = nn.Linear(6, 1, bias=False) if use_stats else None

    def forward(self, x):
        logit = self.base(x[:, :6].long())  # [B]
        if self.extra is not None:
            logit = logit + self.extra(x[:, 6:]).squeeze(1)  # [B, 6] → [B, 1] → [B]
        return logit
