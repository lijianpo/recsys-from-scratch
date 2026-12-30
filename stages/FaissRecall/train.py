"""训练双塔，建立并保存 FAISS 倒排索引。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import faiss
import torch

from stages.FaissRecall.model import make_index
from stages.NegativeSampling.model import train_tower
from stages.common import save, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    faiss.omp_set_num_threads(2)
    data = MovieLens()
    model = train_tower(data)
    vectors = model.movie_vector(torch.arange(data.n_movies) + 1).detach()  # [电影数, D]
    index = make_index(vectors.numpy())
    print("已入库电影", index.ntotal)
    save(
        "FaissRecall",
        {
            "model": model.state_dict(),
            "vectors": vectors,
            "index": torch.tensor(faiss.serialize_index(index)),
        },
    )


if __name__ == "__main__":
    main()
