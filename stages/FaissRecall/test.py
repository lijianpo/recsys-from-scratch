"""分别评价近邻找得准不准、用户喜欢的电影有没有命中。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from time import perf_counter

import faiss

from stages.FaissRecall.model import search
from stages.NegativeSampling.model import build_model
from stages.common import load, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    faiss.omp_set_num_threads(2)
    data = MovieLens()
    state = load("FaissRecall")
    q = data.queries("test")
    tower = build_model(data)
    tower.load_state_dict(state["model"])
    queries = tower.user_vector(data.user_x[q.user, 1:], q.history + 1).detach().numpy()
    vectors = state["vectors"].numpy()  # [电影数, D]
    exact = faiss.IndexFlatIP(vectors.shape[1])
    exact.add(vectors)
    ivf = faiss.deserialize_index(state["index"].numpy())
    # 两种索引都和相同的精确 Top50 比较，包括相同的已看过滤。
    expected = search(exact, queries, q.seen.numpy())  # [B, 50]
    for probes in [0, 2, 8, 32, 64]:
        index = exact if probes == 0 else ivf
        if probes:
            ivf.nprobe = probes
        start = perf_counter()
        top = search(index, queries, q.seen.numpy())  # [B, 50]
        elapsed = perf_counter() - start
        overlap = sum(
            len((set(a) & set(b)) - {-1}) for a, b in zip(top.tolist(), expected.tolist())
        )
        recall = (top == q.target[:, None]).any(1).float().mean()
        name = f"IVF 探查 {probes} 簇" if probes else "精确检索"
        print(
            f"{name}  Top50 重合 {overlap / top.numel():.4f}  Recall@50 {recall:.4f}"
            f"  不足 50 部的用户 {(top < 0).any(1).sum()}  检索及过滤 {elapsed:.3f} 秒"
        )


if __name__ == "__main__":
    main()
