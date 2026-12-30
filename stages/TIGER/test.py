"""真实预测时不给解码器任何目标码字。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from stages.Metrics.model import display, topk_metrics
from stages.common import load, seed_everything
from stages.common.data import MovieLens
from stages.TIGER.model import TIGER
from stages.TIGER.search import build_trie, generate


def main():
    seed_everything()
    data = MovieLens()
    weights = load("TIGER")
    model = TIGER(weights["codes"])
    model.load_state_dict(weights)
    model.eval()
    trie = build_trie(model.codes)
    q = data.queries("test", length=8)
    parts = []
    for ids in torch.arange(len(q.user)).split(64):
        parts.append(generate(model, trie, q.history[ids], q.seen[ids]))
    top = torch.cat(parts)  # [B, 10]
    print("未填满的推荐位", (top < 0).sum().item())
    print(display(topk_metrics(top, q.target, data.n_movies)))
    for movie in top[0, :5].tolist():
        if movie >= 0:
            print(model.codes[movie].tolist(), data.movies.title.iloc[movie])


if __name__ == "__main__":
    main()
