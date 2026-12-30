"""不向候选中插入目标电影。逐层检查命中数、覆盖率、延迟与多样性。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from stages.Metrics.model import display, diversity, topk_metrics
from stages.common import load, seed_everything
from stages.common.data import MovieLens, Queries
from stages.RecSysPipeline.model import Pipeline


def main():
    seed_everything()
    data = MovieLens()
    model = Pipeline(data, load("RecSysPipeline"))
    q = data.queries("test")
    outputs = {"recall": [], "coarse": [], "rank": [], "final": []}
    seconds = torch.zeros(4)
    for ids in torch.arange(len(q.user)).split(128):
        batch = Queries(*(field[ids] for field in q))
        result = model.recommend(batch)
        seconds += torch.tensor(result["seconds"])
        for name, batches in outputs.items():
            batches.append(result[name])
    previous = len(q.user)
    for i, name in enumerate(outputs):
        items = torch.cat(outputs[name])  # [B, 本阶段保留数]
        hits = (items == q.target[:, None]).any(1).sum().item()
        print(
            f"{name}  命中 {hits} 人  保留率 {hits / previous:.4f}  耗时 {seconds[i]:.3f} 秒",
            display(topk_metrics(items, q.target, data.n_movies)),
        )
        previous = hits
        if name in ("rank", "final"):
            top = items[:, :20]  # [B, 20]
            print(
                f"前 20 部多样性 {diversity(data.genres[top]):.4f}",
                display(topk_metrics(top, q.target, data.n_movies)),
            )
    print(f"总耗时 {seconds.sum():.3f} 秒，评估用户 {len(q.user)} 人")

    # 基线：不用后面的模型，直接截取召回结果的前 K 部。名额相同才能公平比较。
    recall = torch.cat(outputs["recall"])  # [B, 500]
    print("\n相同名额下，和召回直接截断比较")
    for name in ["coarse", "rank", "final"]:
        items = torch.cat(outputs[name])  # [B, K]
        baseline = recall[:, : items.size(1)]  # [B, K]
        for label, top in [("召回直接截断", baseline), (name, items)]:
            print(
                f"{label}  多样性 {diversity(data.genres[top]):.4f}",
                display(topk_metrics(top, q.target, data.n_movies)),
            )


if __name__ == "__main__":
    main()
