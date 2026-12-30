"""将历史顺序倒转，观察同一批电影改变先后顺序后模型的表现。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from stages.HSTU.model import HSTU
from stages.Metrics.model import display, topk_metrics
from stages.common import load, seed_everything
from stages.common.data import MovieLens


@torch.no_grad()
def main():
    seed_everything()
    data = MovieLens()
    model = HSTU(data.n_movies)
    model.load_state_dict(load("HSTU"))
    model.eval()
    q = data.queries("test")
    reverse = q.history.clone()
    for row in reverse:
        row[row >= 0] = row[row >= 0].flip(0)
    for name, history in [("原顺序", q.history), ("倒序", reverse)]:
        scores = torch.cat([model(batch) for batch in history.split(512)])  # [B, 电影数]
        items = scores.masked_fill(q.seen, -torch.inf).topk(50).indices  # [B, 50]
        print(name, display(topk_metrics(items, q.target, data.n_movies)))


if __name__ == "__main__":
    main()
