"""计算粗排之后还能保留多少召回阶段命中的目标。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from time import perf_counter

import torch

from stages.CoarseRanking.model import SmallMLP, keep_top, score_candidates
from stages.common import load, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    state = load("CoarseRanking")
    model = SmallMLP(data.sizes)
    model.load_state_dict(state["coarse"])
    q = data.queries("test")
    scores = torch.zeros_like(q.seen, dtype=torch.float32)  # [B, 电影数]
    for movie in q.history[:, -3:].T:
        scores += state["similarity"][movie.clamp(min=0)] * (movie >= 0)[:, None]
    items = scores.masked_fill(q.seen, -torch.inf).topk(500).indices  # [B, 500]
    hits = (items == q.target[:, None]).any(1).sum()
    print(f"召回 500 部命中 {hits} 人")
    start = perf_counter()
    coarse = score_candidates(model, data, q.user, items)  # [B, 500]
    print(f"粗排打分耗时 {perf_counter() - start:.3f} 秒")
    for k in [50, 100, 200]:
        # 保留一部分召回原始顺序的信息，避免完全丢掉用户近期兴趣。
        rank_prior = torch.linspace(1, 0, items.size(1))  # [500]
        for name, top in [
            ("召回原序", items[:, :k]),
            ("小网络", keep_top(items, coarse, k)),
            ("混合", keep_top(items, coarse + 0.5 * rank_prior, k)),
        ]:
            kept = (top == q.target[:, None]).any(1).sum()
            print(f"{name}  保留 {k} 部  正样本保留率 {kept / hits:.4f}")


if __name__ == "__main__":
    main()
