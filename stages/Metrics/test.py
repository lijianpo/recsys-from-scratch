"""对同一个模型，分别评价打分和推荐列表。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from LR.model import LR
from stages.Metrics.model import binary_metrics, display, diversity, topk_metrics
from stages.common import load, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import predict


def main():
    seed_everything()
    data = MovieLens()
    model = LR(data.sizes)
    model.load_state_dict(load("Metrics"))
    x, y = data.examples(data.test)  # [N, 6]，[N]
    print(display(binary_metrics(x[:, 0], y, predict(model, x))))

    # LR 的用户项对每部电影相同。固定用户为 0 即可得到所有用户共享的顺序。
    q = data.queries("test")
    movie = torch.arange(data.n_movies)
    scores = predict(model, data.features(torch.zeros_like(movie), movie))  # [电影数]
    top = scores.expand_as(q.seen).masked_fill(q.seen, -torch.inf).topk(20).indices  # [B, 20]
    print(display(topk_metrics(top, q.target, data.n_movies)))
    print(f"列表多样性 {diversity(data.genres[top]):.4f}")


if __name__ == "__main__":
    main()
