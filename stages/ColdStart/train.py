"""分别留出一组用户和一组电影，模拟 ID 从未出现的情况。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.ColdStart.model import estimate_popularity
from stages.common import save, seed_everything
from stages.common.data import MovieLens


def main():
    seed_everything()
    data = MovieLens()
    popularity = estimate_popularity(data)
    print("已知用户中最热门的电影", data.movies.title.iloc[popularity.argmax().item()])
    save("ColdStart", popularity)


if __name__ == "__main__":
    main()
