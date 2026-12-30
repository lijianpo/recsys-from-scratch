"""报告测试集曲线，最终分数沿用验证集选出的权重。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.MultiObjective.model import Rankers, evaluate_weights
from stages.common import load, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    state = load("MultiObjective")
    results = evaluate_weights(data, data.test, Rankers(data.sizes, state))
    weight = state["weight"]
    print(f"验证集选中 {weight}，测试 NDCG@10 {results[weight]:.4f}")


if __name__ == "__main__":
    main()
