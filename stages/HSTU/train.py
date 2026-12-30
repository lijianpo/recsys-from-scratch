"""用最近 20 部喜欢的电影预测下一部。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from torch.nn import functional as F

from stages.HSTU.model import HSTU
from stages.common import save, seed_everything
from stages.common.data import MovieLens
from stages.common.sequences import training_windows


def main():
    seed_everything()
    data = MovieLens()
    _, history, target = training_windows(data)  # [N]，[N, L]，[N]
    model = HSTU(data.n_movies)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    q = data.queries("valid")
    best = -1
    for epoch in range(1, 5):
        model.train()
        for ids in torch.randperm(len(target)).split(512):
            loss = F.cross_entropy(model(history[ids]), target[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(batch) for batch in q.history.split(512)])  # [B, 电影数]
            top = logits.masked_fill(q.seen, -torch.inf).topk(50).indices  # [B, 50]
            recall = (top == q.target[:, None]).any(1).float().mean().item()
        print(f"第 {epoch} 轮  验证 Recall@50 {recall:.4f}")
        if recall > best:
            best = recall
            save("HSTU", model.state_dict())


if __name__ == "__main__":
    main()
