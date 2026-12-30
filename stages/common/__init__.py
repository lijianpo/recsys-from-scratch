"""六阶段练习共用的随机种子和本地文件工具。"""

import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]  # 仓库根目录
STAGES = ROOT / "stages"  # 六阶段练习所在目录


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def save(folder, state):
    path = STAGES / folder / "result.pt"
    torch.save(state, path)
    print(f"已保存到 {path.relative_to(ROOT)}")


def load(folder):
    path = STAGES / folder / "result.pt"
    if not path.exists():
        raise SystemExit(f"请先在仓库根目录执行 python stages/{folder}/train.py")
    return torch.load(path, map_location="cpu", weights_only=True)
