"""一个电影对应一个码字。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.common import save, seed_everything
from stages.VQVAE.data import movie_vectors, split_vectors
from stages.VQVAE.model import Codebook, train_codec


def main():
    seed_everything()
    vectors, _ = movie_vectors()
    train, _ = split_vectors(vectors)
    model = train_codec(train, Codebook())
    save("VQVAE", model.state_dict())


if __name__ == "__main__":
    main()
