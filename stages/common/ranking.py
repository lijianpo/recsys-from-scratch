"""精排练习共用训练循环。单输出和多输出都用二分类交叉熵。"""

import torch
from torch.nn import functional as F


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(4096)])  # [N]


def fit(model, train, valid, epochs=3, lr=0.003, seed=42):
    """训练段更新参数，验证段选轮数。返回验证损失最小的权重。"""
    x, y = train  # [N, 特征数]，[N]
    vx, vy = valid
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(y), generator=generator).split(2048):
            loss = F.binary_cross_entropy_with_logits(model(x[ids]), y[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        valid_loss = F.binary_cross_entropy_with_logits(predict(model, vx), vy).item()
        print(f"第 {epoch} 轮  验证 LogLoss {valid_loss:.4f}")
        if valid_loss < best_loss:
            best_loss = valid_loss
            best = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)
    return best
