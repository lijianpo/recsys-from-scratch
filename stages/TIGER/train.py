"""先从电影元数据学习 RQ-VAE，再从用户行为学习生成下一部电影的编码。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from torch.nn import functional as F

from stages.common import save, seed_everything
from stages.common.data import MovieLens
from stages.common.sequences import training_windows
from stages.RQVAE.train import fit_codes
from stages.TIGER.model import TIGER


def main():
    seed_everything()
    codes = fit_codes()["ids"]  # [电影数, 4]
    data = MovieLens()
    _, history, target = training_windows(data, length=8, per_user=10)  # [N]，[N, 8]，[N]
    model = TIGER(codes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for epoch in range(1, 6):
        total = 0
        for ids in torch.randperm(len(target)).split(256):
            logits = model(history[ids], target[ids])  # [B, 4, 词表大小]
            loss = F.cross_entropy(logits.flatten(0, 1), codes[target[ids]].flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        print(f"第 {epoch} 轮  每个码字的平均交叉熵 {total / len(target):.4f}")
    save("TIGER", model.state_dict())


if __name__ == "__main__":
    main()
