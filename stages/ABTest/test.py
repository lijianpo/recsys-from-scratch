"""查看单次实验，再重复 200 次观察误报率和功效。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.ABTest.model import compare, experiment
from stages.common import load, seed_everything


def main():
    seed_everything()
    for name, (a, b) in load("ABTest").items():
        diff, low, high, p = compare(a, b)
        print(
            f"{name}  组人数 {len(a)}/{len(b)}  A {a.float().mean():.2%}  B {b.float().mean():.2%}"
        )
        print(f"差异 {100 * diff:.2f} 个百分点  95% 区间 [{low:.2%}, {high:.2%}]  p={p:.4g}")
        rate_b = 0.10 if name == "AA" else 0.11
        trials = [experiment(len(a) + len(b), 0.10, rate_b, seed) for seed in range(200)]
        detected = sum(compare(left, right)[-1] < 0.05 for left, right in trials)
        print(f"重复模拟的显著比例 {detected / 200:.2%}")


if __name__ == "__main__":
    main()
