"""比较每多用一个码本，剩余误差怎样变化。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from torch.nn.functional import mse_loss

from stages.common import load, seed_everything
from stages.RQVAE.model import ResidualQuantizer
from stages.VQVAE.data import movie_vectors, split_vectors
from stages.VQVAE.model import VQVAE


@torch.no_grad()
def main():
    seed_everything()
    state = load("RQVAE")
    vectors, titles = movie_vectors()
    _, test = split_vectors(vectors)
    model = VQVAE(vectors.size(1), ResidualQuantizer())
    model.load_state_dict(state["weights"])
    z = model.encoder(test)  # [B, 16]
    total = torch.zeros_like(z)
    for i, book in enumerate(model.quantizer.books, 1):
        nearest, codes, _ = book(z - total)  # [B, 16]，[B, 1]，标量
        total += nearest
        loss = mse_loss(model.decoder(total), test)
        print(f"前 {i} 层 重建 MSE {loss:.5f}  本层使用 {len(codes.unique())} 个码字")
    ids = state["ids"]  # [电影数, 4]
    print("追加区分码前后唯一编码数", len(ids[:, :-1].unique(dim=0)), len(ids.unique(dim=0)))
    for title, code in zip(titles[:5], ids[:5]):
        print(code.tolist(), title)


if __name__ == "__main__":
    main()
