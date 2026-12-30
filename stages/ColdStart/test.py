"""新用户只提供 0、1 或 5 部喜欢的影片。新电影只使用类型。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from stages.ColdStart.model import recommend
from stages.Metrics.model import display, topk_metrics
from stages.common import load, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    q = data.queries("test")
    popularity = load("ColdStart")
    # 三组对比使用同一批用户，只改变给算法看的历史条数。
    new_users = (q.user % 5 == 0) & (q.history[:, -5] >= 0)
    for length in [0, 1, 5]:
        history = q.history[new_users, q.history.size(1) - length :]  # [B, length]
        blocked = torch.zeros(len(history), data.n_movies, dtype=torch.bool)  # [B, 电影数]
        blocked.scatter_(1, history, True)
        top = recommend(data.genres, popularity, history, blocked, 50, weight=0.6)  # [B, 50]
        print(
            f"新用户 {len(top)} 人，给出 {length} 部",
            display(topk_metrics(top, q.target[new_users], data.n_movies)),
        )

    # 在留出的新电影中选择。屏蔽历史里的新电影，防止用它们构造用户画像。
    new_items = (q.target % 5 == 0) & (q.user % 5 != 0)
    history = q.history[new_items].clone()  # [B, 20]
    history[history % 5 == 0] = -1
    old = torch.arange(data.n_movies) % 5 != 0
    blocked = q.seen[new_items] | old  # [B, 电影数]
    top = recommend(data.genres, popularity, history, blocked, 50, weight=1)
    print(
        "新电影池内按类型召回", display(topk_metrics(top, q.target[new_items], int((~old).sum())))
    )


if __name__ == "__main__":
    main()
