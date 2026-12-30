"""既看单路效果，也看通道之间是否互补。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.Metrics.model import display, topk_metrics
from stages.MultiRecall.model import Channels, alternatives
from stages.common import load, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    state = load("MultiRecall")
    q = data.queries("test")
    channels = Channels(data, state).retrieve(q, 50)
    merged = alternatives(channels, data.n_movies, 50)
    methods = {**channels, **merged}
    for name, top in methods.items():
        print(name, display(topk_metrics(top, q.target, data.n_movies)))
    print("验证集选择", state["best"])
    cf, tower = channels["ItemCF"], channels["YoutubeDNN"]
    overlap = sum(len(set(a) & set(b)) for a, b in zip(cf.tolist(), tower.tolist()))
    print(f"两路平均重合 {overlap / len(cf):.2f} 部")
    first = (cf == q.target[:, None]).any(1)
    second = (tower == q.target[:, None]).any(1)
    print(
        "仅 ItemCF 命中",
        (first & ~second).sum().item(),
        "仅双塔命中",
        (second & ~first).sum().item(),
    )
    # 活跃度只能从请求之前的记录统计。每一组都用验证集选出的同一个方案。
    seen = q.seen.sum(1)
    groups = {
        "少于 50 部": seen < 50,
        "50 到 199 部": (seen >= 50) & (seen < 200),
        "至少 200 部": seen >= 200,
    }
    chosen = methods[state["best"]]
    for name, mask in groups.items():
        metrics = topk_metrics(chosen[mask], q.target[mask], data.n_movies)
        print(f"历史评分 {name}  {mask.sum()} 人", display(metrics))


if __name__ == "__main__":
    main()
