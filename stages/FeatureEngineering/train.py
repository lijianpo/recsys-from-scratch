"""固定模型和样本，只改变是否使用六个统计特征。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.FeatureEngineering.model import FeatureLR, examples
from stages.common import save, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import fit


def main():
    seed_everything()
    data = MovieLens()
    train, valid = examples(data, data.train), examples(data, data.valid)
    weights = {}
    for use_stats in [False, True]:
        print("加入统计特征", use_stats)
        weights[use_stats] = fit(FeatureLR(data.sizes, use_stats), train, valid)
    save("FeatureEngineering", weights)


if __name__ == "__main__":
    main()
