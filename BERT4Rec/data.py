"""第 1 步:读取 MovieLens-1M,构造每个用户的观影序列。

序列推荐:根据用户按时间顺序看过的电影,预测他下一部会看哪部。
    用户打过分就算 "看过",不区分分数高低(论文的通用做法)
    每个用户看的最后一部 -> 测试,倒数第二部 -> 验证,其余 -> 训练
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

MAX_LEN = 200  # 序列最长 200,更早的电影不用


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
    """返回每个用户的观影序列、电影数量和电影名。电影编号从 1 开始,0 留给填充。"""
    download()
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    movies = read_file("movies", ["movie_id", "title", "genres"])

    movie_index = {movie_id: i + 1 for i, movie_id in enumerate(movies["movie_id"])}
    ratings["movie"] = ratings["movie_id"].map(movie_index)
    titles = ["(填充)"] + movies["title"].tolist()  # 第 i 部电影的名字

    # 按用户、时间排序后,把每个用户看过的电影连成一个列表
    ratings = ratings.sort_values(["user_id", "time"], kind="stable")
    sequences = ratings.groupby("user_id")["movie"].apply(list).tolist()
    return sequences, len(movies), titles


def pad(sequence):
    """只保留最近的 MAX_LEN 部电影,不足的在前面补 0。"""
    sequence = sequence[-MAX_LEN:]
    return [0] * (MAX_LEN - len(sequence)) + sequence


if __name__ == "__main__":
    sequences, num_movies, titles = load_data()
    lengths = [len(s) for s in sequences]
    print("用户数:", len(sequences), " 电影数:", num_movies)
    print("序列长度:最短", min(lengths), " 最长", max(lengths), " 平均", sum(lengths) // len(lengths))
    print("第一个用户最早看的 5 部电影:", [titles[i] for i in sequences[0][:5]])
