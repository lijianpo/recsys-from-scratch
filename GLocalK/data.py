"""第 1 步:读取 MovieLens-1M,构造 "电影 x 用户" 的评分矩阵。

GLocal-K 做的是评分预测:预测用户会给电影打几分(1~5 分),用 RMSE 评估。
它不使用用户和电影的任何特征,只用评分矩阵:
    每一行是一部电影,每一列是一个用户,格子里是评分,没打过分的格子是 0
"""
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# 公共数据目录 ../data,多个项目共用,不用重复下载
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download():
    """如果本地没有数据,就下载并解压。"""
    if os.path.exists(f"{DATA_DIR}/ml-1m/ratings.dat"):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = f"{DATA_DIR}/ml-1m.zip"
    if not os.path.exists(zip_path):
        print("正在下载 MovieLens-1M(约 6MB)...")
        # 先下载到临时文件,成功后再改名,避免中断后留下不完整的 zip
        urllib.request.urlretrieve(DATA_URL, zip_path + ".tmp")
        os.rename(zip_path + ".tmp", zip_path)
    with zipfile.ZipFile(zip_path) as f:
        f.extractall(DATA_DIR)


def read_file(name, columns):
    """读取一个 .dat 文件,列之间用 :: 分隔。"""
    return pd.read_csv(f"{DATA_DIR}/ml-1m/{name}.dat", sep="::", names=columns,
                       engine="python", encoding="latin-1")


def load_data():
    """返回训练、验证、测试三个评分矩阵(形状都是 [电影数, 用户数])和电影名。

    按论文的做法随机切分:90% 的评分用于训练,10% 用于测试。
    训练部分再拿出 5% 做验证,用来挑选最好的模型。
    """
    download()
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    movies = read_file("movies", ["movie_id", "title", "genres"])

    # 1. 把电影和用户编号成 0, 1, 2, ...(只有被打过分的 3706 部电影)
    movie = ratings["movie_id"].astype("category")
    user = ratings["user_id"].astype("category")
    rows = torch.tensor(movie.cat.codes.values, dtype=torch.long)
    columns = torch.tensor(user.cat.codes.values, dtype=torch.long)
    values = torch.tensor(ratings["rating"].values, dtype=torch.float32)
    titles = movie.cat.categories.map(dict(zip(movies["movie_id"], movies["title"]))).tolist()

    # 2. 打乱后切分(随机种子固定,保证每次切分结果相同)
    order = torch.randperm(len(values), generator=torch.Generator().manual_seed(42))
    n_test = int(len(values) * 0.1)
    n_valid = int(len(values) * 0.9 * 0.05)
    parts = [order[n_test + n_valid:], order[n_test:n_test + n_valid], order[:n_test]]

    # 3. 每一部分放进一个矩阵
    shape = (len(movie.cat.categories), len(user.cat.categories))
    matrices = []
    for index in parts:
        matrix = torch.zeros(shape)
        matrix[rows[index], columns[index]] = values[index]
        matrices.append(matrix)
    train, valid, test = matrices
    return train, valid, test, titles


if __name__ == "__main__":
    train, valid, test, titles = load_data()
    print("评分矩阵的形状(电影数, 用户数):", tuple(train.shape))
    print("评分个数(训练/验证/测试):", [int((m > 0).sum()) for m in (train, valid, test)])
    print("训练矩阵中有评分的格子比例:", round((train > 0).float().mean().item(), 4))
