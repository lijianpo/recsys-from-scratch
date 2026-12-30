"""训练三个码本。最后一列只用于解决编码碰撞。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.common import save, seed_everything
from stages.RQVAE.model import ResidualQuantizer, unique_ids
from stages.VQVAE.data import movie_vectors, split_vectors
from stages.VQVAE.model import train_codec


def fit_codes():
    vectors, _ = movie_vectors()
    train, _ = split_vectors(vectors)
    model = train_codec(train, ResidualQuantizer())
    _, codes, _ = model(vectors)
    return {"weights": model.state_dict(), "ids": unique_ids(codes)}


if __name__ == "__main__":
    seed_everything()
    save("RQVAE", fit_codes())
