"""各组重新设置相同的初始种子。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.NegativeSampling.model import METHODS, train_tower
from stages.common import save, seed_everything
from stages.common.data import MovieLens


def main():
    data = MovieLens()
    weights = {}
    for method in METHODS:
        seed_everything()
        weights[method] = train_tower(data, method).state_dict()
    save("NegativeSampling", weights)


if __name__ == "__main__":
    main()
