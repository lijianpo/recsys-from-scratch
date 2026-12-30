"""训练一个轻量级的粗排模型，并准备 ItemCF 召回所需的相似度。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ItemCF.model import movie_similarity
from stages.CoarseRanking.model import SmallMLP
from stages.common import save, seed_everything
from stages.common.data import MovieLens, training_likes
from stages.common.ranking import fit


def main():
    seed_everything()
    data = MovieLens()
    weights = fit(
        SmallMLP(data.sizes),
        data.examples(data.train),
        data.examples(data.valid),
        epochs=5,
        lr=0.006,
    )
    save("CoarseRanking", {"coarse": weights, "similarity": movie_similarity(training_likes(data))})


if __name__ == "__main__":
    main()
