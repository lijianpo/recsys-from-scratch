"""用最简单的 LR 产生真实的打分结果。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from LR.model import LR
from stages.common import save, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import fit


def main():
    seed_everything()
    data = MovieLens()
    model = LR(data.sizes)
    weights = fit(model, data.examples(data.train), data.examples(data.valid))
    save("Metrics", weights)


if __name__ == "__main__":
    main()
