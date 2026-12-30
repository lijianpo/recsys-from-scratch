"""服务与离线实验共用同一份权重。缺少时从头训练。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.common import STAGES
from stages.RecSysPipeline.train import train_pipeline


def prepare():
    path = STAGES / "RecSysPipeline" / "result.pt"
    if not path.exists():
        train_pipeline()
    print("使用权重", path)


if __name__ == "__main__":
    prepare()
