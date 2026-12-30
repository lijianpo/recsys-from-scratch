"""在仓库根目录用 python stages/run.py --stage 1 运行一组练习。"""

import argparse
import subprocess
import sys
from pathlib import Path

STAGES_DIR = Path(__file__).resolve().parent
STAGES = {
    1: ["Metrics", "Benchmark", "NegativeSampling", "MultiRecall"],
    2: ["ColdStart", "FeatureEngineering", "MultiObjective", "Distillation"],
    3: ["FaissRecall", "CoarseRanking", "RecSysPipeline"],
    4: ["ExploreExploit", "ABTest", "SampleBias"],
    5: ["VQVAE", "RQVAE", "TIGER", "HSTU"],
    6: ["ModelServing", "Demo"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--stage", type=int, choices=STAGES, help="运行指定阶段")
    choice.add_argument("--all", action="store_true", help="按顺序运行六个阶段")
    parser.add_argument("--test-only", action="store_true", help="复用已训练的权重，仅运行测试")
    args = parser.parse_args()
    if not (args.stage or args.all):
        for number, projects in STAGES.items():
            print(f"阶段 {number}  " + " → ".join(projects))
        return
    numbers = STAGES if args.all else [args.stage]
    for number in numbers:
        for name in STAGES[number]:
            # Demo 与服务共用模型。批量测试只发进程内请求，不常驻端口。
            scripts = ["test.py"] if args.test_only or name == "Demo" else ["train.py", "test.py"]
            for script in scripts:
                print(f"\n阶段 {number}  {name}/{script}", flush=True)
                subprocess.run([sys.executable, script], cwd=STAGES_DIR / name, check=True)


if __name__ == "__main__":
    main()
