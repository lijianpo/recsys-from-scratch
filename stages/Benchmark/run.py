"""一条命令完成训练与测试。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.Benchmark.test import evaluate
from stages.Benchmark.train import train

if __name__ == "__main__":
    train()
    evaluate()
