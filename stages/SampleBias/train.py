"""采集模拟曝光日志。保存动作和奖励，估计器无法看到其余频道的反事实点击。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.common import save, seed_everything
from stages.SampleBias.data import collect


def main():
    seed_everything()
    save("SampleBias", [collect(5000, seed) for seed in range(100)])


if __name__ == "__main__":
    main()
