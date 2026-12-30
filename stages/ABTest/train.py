"""在观察结果前确定流量规模，生成 A/A 和 A/B 两组模拟实验。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.ABTest.model import experiment, sample_size
from stages.common import save, seed_everything


def main():
    seed_everything()
    n = 2 * sample_size(0.10, 0.01)
    print(f"目标检测 1 个百分点的差异，计划共 {n} 位用户")
    save("ABTest", {"AA": experiment(n, 0.10, 0.10, 42), "AB": experiment(n, 0.10, 0.11, 43)})


if __name__ == "__main__":
    main()
