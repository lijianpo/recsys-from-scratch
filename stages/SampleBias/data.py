"""推荐位只有一个。日志策略偏爱热门频道，目标策略给四个频道均等机会。"""

import torch

LOGGING = torch.tensor([0.70, 0.20, 0.08, 0.02])
TARGET = torch.tensor([0.25, 0.25, 0.25, 0.25])
CLICK_RATE = torch.tensor([0.06, 0.12, 0.18, 0.30])


def collect(n, seed):
    rng = torch.Generator().manual_seed(seed)
    arm = torch.multinomial(LOGGING, n, replacement=True, generator=rng)  # [n]
    click = (torch.rand(n, generator=rng) < CLICK_RATE[arm]).float()  # [n]
    return arm, click
