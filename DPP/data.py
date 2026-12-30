"""第 1 步:准备重排的数据。

    每个用户的评分按时间排序,前一半 -> 训练精排模型
                              后一半 -> 最近的 50 部作为候选,由精排模型打分
    重排的任务:从 50 部候选中选出 20 部,并排好顺序

候选都是用户真正评过分的电影,所以知道他喜不喜欢每一部(评分 >= 4)。
"""
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ranker import train_ranker

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# 公共数据目录 ../data,多个项目共用,不用重复下载
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 精排模型的输入特征,全部是类别特征
FEATURES = ["user_id", "gender", "age", "occupation", "movie_id", "genre"]

NUM_CANDIDATES = 50  # 每个用户的候选电影数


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


def load_ratings():
    """读取三张表,拼成一张大表。返回大表、每部电影的类型向量、电影名、每个特征的取值个数。"""
    download()
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    users = read_file("users", ["user_id", "gender", "age", "occupation", "zip"])
    movies = read_file("movies", ["movie_id", "title", "genres"])

    # 类型向量:有这个类型就是 1,没有就是 0。再把长度变成 1,这样点积就是余弦相似度
    genres = torch.tensor(movies["genres"].str.get_dummies("|").values, dtype=torch.float32)
    genres = F.normalize(genres, dim=1)            # [电影数, 18]
    movies["movie"] = range(len(movies))           # 电影在 genres 中的行号
    movies["genre"] = movies["genres"].str.split("|").str[0]  # 精排模型只用第一个类型

    df = ratings.merge(users, on="user_id").merge(movies, on="movie_id")
    df["like"] = (df["rating"] >= 4).astype(int)
    feature_sizes = []
    for name in FEATURES:  # 把每个特征的取值编号成 0, 1, 2, ...
        df[name] = df[name].astype("category").cat.codes
        feature_sizes.append(int(df[name].max()) + 1)
    df = df.sort_values(["user_id", "time"], kind="stable").reset_index(drop=True)
    return df, genres, movies["title"].tolist(), feature_sizes


def add_ranking_score(df, feature_sizes):
    """每个用户前一半的评分用来训练精排模型,再给后一半打分。返回后一半的表格、分数和隐藏向量。"""
    order = df.groupby("user_id").cumcount()                  # 这是用户的第几条评分
    total = df.groupby("user_id")["like"].transform("size")   # 用户一共有几条评分
    first_half = df[order < total // 2]
    second_half = df[order >= total // 2].reset_index(drop=True)

    x = torch.tensor(first_half[FEATURES].values, dtype=torch.long)
    like = torch.tensor(first_half["like"].values, dtype=torch.float32)
    ranker = train_ranker(x, like, feature_sizes)
    with torch.no_grad():
        score, hidden = ranker(torch.tensor(second_half[FEATURES].values, dtype=torch.long))
    return second_half, score, hidden


def load_data():
    """返回验证集、测试集和电影名。每一行是一个用户的 50 部候选电影,按精排分数从高到低排列。"""
    df, genres, titles, feature_sizes = load_ratings()
    df, score, _ = add_ranking_score(df, feature_sizes)

    # 每个用户取最近的 50 部。rows 是它们在表格中的行号
    rows = [index[-NUM_CANDIDATES:] for index in df.groupby("user_id").indices.values()
            if len(index) >= NUM_CANDIDATES]
    rows = torch.tensor(np.array(rows))                            # [用户数, 50]
    order = score[rows].argsort(dim=1, descending=True)
    rows = rows.gather(1, order)                                   # 按精排分数排序

    movie = torch.tensor(df["movie"].values)[rows]                 # [用户数, 50]
    like = torch.tensor(df["like"].values, dtype=torch.float32)[rows]
    data = {
        "movie": movie,
        "score": torch.sigmoid(score[rows]),   # 精排预测的喜欢概率 [用户数, 50]
        "genre": genres[movie],                # 类型向量 [用户数, 50, 18]
        "like": like,                          # 真实喜好 [用户数, 50]
    }

    # 一部都不喜欢的用户,怎么排都一样,去掉。剩下的用户一半用于验证,一半用于测试
    users = torch.where(like.sum(dim=1) > 0)[0]
    users = users[torch.randperm(len(users), generator=torch.Generator().manual_seed(42))]
    half = len(users) // 2
    valid = {name: value[users[:half]] for name, value in data.items()}
    test = {name: value[users[half:]] for name, value in data.items()}
    return valid, test, titles


if __name__ == "__main__":
    valid, test, titles = load_data()
    print("用户数(验证/测试):", len(valid["movie"]), len(test["movie"]))
    print("喜欢的比例:", round(test["like"].mean().item(), 3))
    print("第一个用户精排分数最高的 5 部候选:")
    for i in range(5):
        print(f"  分数 {test['score'][0, i]:.3f}  喜欢 {int(test['like'][0, i])}  "
              f"{titles[test['movie'][0, i]]}")
