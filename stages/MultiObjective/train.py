"""只用验证集确定融合权重。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.MultiObjective.model import Rankers, evaluate_weights, fit_rankers
from stages.common import save, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    state = fit_rankers(data)
    results = evaluate_weights(data, data.valid, Rankers(data.sizes, state))
    state["weight"] = max(results, key=results.get)
    save("MultiObjective", state)


if __name__ == "__main__":
    main()
