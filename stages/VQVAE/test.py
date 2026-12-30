"""观察同一码字下的影片和重建误差。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from torch.nn.functional import mse_loss

from stages.common import load, seed_everything
from stages.VQVAE.data import movie_vectors, split_vectors
from stages.VQVAE.model import VQVAE, Codebook


@torch.no_grad()
def main():
    seed_everything()
    vectors, titles = movie_vectors()
    train, test = split_vectors(vectors)
    model = VQVAE(vectors.size(1), Codebook())
    model.load_state_dict(load("VQVAE"))
    reconstruction, codes, _ = model(test)  # [B, 特征数]，[B, 1]，标量
    print(f"重建 MSE {mse_loss(reconstruction, test):.5f}  使用码字 {codes.unique().numel()}/32")
    print(f"均值基线 MSE {mse_loss(train.mean(0).expand_as(test), test):.5f}")
    _, codes, _ = model(vectors)
    neighbors = (codes[:, 0] == codes[0, 0]).nonzero().flatten()
    for i in neighbors[:5]:
        print(codes[i].item(), titles[i])


if __name__ == "__main__":
    main()
