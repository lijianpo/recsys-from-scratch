"""同时比较模型大小和效果。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sklearn.metrics import roc_auc_score

from DeepFM.model import DeepFM
from stages.CoarseRanking.model import SmallMLP
from stages.common import load, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import predict


def main():
    seed_everything()
    data = MovieLens()
    x, y = data.examples(data.test)
    for name, weights in load("Distillation").items():
        model = DeepFM(data.sizes) if name == "teacher" else SmallMLP(data.sizes)
        model.load_state_dict(weights)
        auc = roc_auc_score(y, predict(model, x))
        print(f"{name:10} 参数量 {sum(p.numel() for p in model.parameters())}  AUC {auc:.4f}")


if __name__ == "__main__":
    main()
