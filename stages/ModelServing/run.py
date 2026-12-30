"""仅监听本机，在浏览器访问 http://127.0.0.1:8000/ 或 /docs 。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse

import uvicorn

from stages.ModelServing.train import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    prepare()
    uvicorn.run("stages.ModelServing.app:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
