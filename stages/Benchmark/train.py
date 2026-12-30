"""所有模型使用相同数据、超参数和批次顺序。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
from time import perf_counter

from stages.Benchmark.model import MODELS
from stages.common import save, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import fit


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("至少训练一轮")
    seed_everything()
    data = MovieLens(args.split)
    train_set = data.examples(data.train)
    valid_set = data.examples(data.valid)
    runs = []
    for name in args.models:
        for seed in args.seeds:
            print(f"{name}  seed={seed}")
            seed_everything(seed)
            model = MODELS[name](data.sizes)
            start = perf_counter()
            weights = fit(model, train_set, valid_set, epochs=args.epochs, seed=seed)
            runs.append(
                {"model": name, "seed": seed, "weights": weights, "seconds": perf_counter() - start}
            )
    save("Benchmark", {"split": args.split, "epochs": args.epochs, "runs": runs})


if __name__ == "__main__":
    train()
