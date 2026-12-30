"""每个种子保留一行原始结果，再按模型汇总。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from time import perf_counter

import pandas as pd

from stages.Benchmark.model import MODELS
from stages.Metrics.model import binary_metrics
from stages.common import load, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import predict


def evaluate():
    seed_everything()
    state = load("Benchmark")
    data = MovieLens(state["split"])
    x, y = data.examples(data.test)  # [N, 6]，[N]
    rows = []
    for run in state["runs"]:
        model = MODELS[run["model"]](data.sizes)
        model.load_state_dict(run["weights"])
        predict(model, x[:512])  # 预热
        start = perf_counter()
        logits = predict(model, x)  # [N]
        ms = (perf_counter() - start) * 1000
        rows.append(
            {
                "model": run["model"],
                "seed": run["seed"],
                "split": state["split"],
                "epochs": state["epochs"],
                "参数量": sum(p.numel() for p in model.parameters()),
                "训练秒": run["seconds"],
                "测试集推理毫秒": ms,
                **binary_metrics(x[:, 0], y, logits),
            }
        )
    results = pd.DataFrame(rows)
    results.to_csv(Path(__file__).with_name("results.csv"), index=False)
    print(
        results.groupby("model")
        .agg(
            {
                "AUC": ["mean", "std"],
                "GAUC": "mean",
                "LogLoss": "mean",
                "参数量": "first",
                "训练秒": "mean",
                "测试集推理毫秒": "mean",
            }
        )
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    evaluate()
