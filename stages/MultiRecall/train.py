"""训练各路候选，在验证集选择一种融合方案。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.MultiRecall.model import Channels, alternatives, fit_channels
from stages.common import save, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    state = fit_channels(data)
    q = data.queries("valid")
    channels = Channels(data, state).retrieve(q, 50)
    scores = {}
    merged = alternatives(channels, data.n_movies, 50)
    for name, items in {**channels, **merged}.items():
        scores[name] = (items == q.target[:, None]).any(1).float().mean().item()
        print(f"{name}  验证 Recall@50 {scores[name]:.4f}")
    state["best"] = max(scores, key=scores.get)
    save("MultiRecall", state)


if __name__ == "__main__":
    main()
