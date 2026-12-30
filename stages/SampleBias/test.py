"""比较 100 轮估计的偏差和波动。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from stages.common import load, seed_everything
from stages.SampleBias.data import CLICK_RATE, LOGGING, TARGET
from stages.SampleBias.model import estimate


def main():
    seed_everything()
    truth = TARGET @ CLICK_RATE
    print(f"目标策略真实期望点击率 {truth:.2%}")
    runs = [estimate(arm, click, LOGGING, TARGET) for arm, click in load("SampleBias")]
    for name in runs[0]:
        values = torch.stack([run[name] for run in runs])  # [100]
        print(
            f"{name}  均值 {values.mean():.2%}  偏差 {values.mean() - truth:+.2%}  标准差 {values.std():.2%}"
        )


if __name__ == "__main__":
    main()
