"""保持测试候选集不变，在电影全集上评估不同的训练方法。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.Metrics.model import display, topk_metrics
from stages.NegativeSampling.model import build_model, tower_scores
from stages.common import load, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    q = data.queries("test")
    model = build_model(data)
    for method, weights in load("NegativeSampling").items():
        model.load_state_dict(weights)
        top = tower_scores(model.eval(), data, q).topk(50).indices  # [B, 50]
        print(method, display(topk_metrics(top, q.target, data.n_movies)))


if __name__ == "__main__":
    main()
