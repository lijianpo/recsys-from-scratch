"""从原始数据独立训练整条链路。无需运行旧目录，也不会覆盖其他模型。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.CoarseRanking.model import SmallMLP
from stages.MultiObjective.model import Rankers, evaluate_weights, fit_rankers
from stages.MultiRecall.model import fit_channels
from stages.common import save, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import fit


def train_pipeline():
    seed_everything()
    data = MovieLens()
    recall = fit_channels(data)
    seed_everything()
    coarse = fit(
        SmallMLP(data.sizes),
        data.examples(data.train),
        data.examples(data.valid),
        epochs=5,
        lr=0.006,
    )
    seed_everything()
    rankers = fit_rankers(data)
    results = evaluate_weights(data, data.valid, Rankers(data.sizes, rankers))
    weight = max(results, key=results.get)
    save(
        "RecSysPipeline", {"recall": recall, "coarse": coarse, "rankers": rankers, "weight": weight}
    )


if __name__ == "__main__":
    train_pipeline()
