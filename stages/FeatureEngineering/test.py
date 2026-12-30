"""测试时沿用训练段的历史统计。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.FeatureEngineering.model import FeatureLR, examples
from stages.Metrics.model import binary_metrics, display
from stages.common import load, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import predict


def main():
    seed_everything()
    data = MovieLens()
    x, y = examples(data, data.test)
    for use_stats, weights in load("FeatureEngineering").items():
        model = FeatureLR(data.sizes, use_stats)
        model.load_state_dict(weights)
        print("加入统计特征", use_stats, display(binary_metrics(x[:, 0], y, predict(model, x))))


if __name__ == "__main__":
    main()
