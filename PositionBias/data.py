"""第 1 步:读取并处理 MovieLens-1M 数据集。

MovieLens 没有展示位置,所以我们模拟一个有位置偏差的系统:
    1. 每个用户的电影每 10 部组成一页,旧系统按热度从高到低排成第 1~10 位
    2. 位置越靠后,用户越可能根本没看到
    3. 点击 = 看到了 且 喜欢(评分 >= 4)
训练时只能用点击 click,和真实系统一样;
但因为是模拟的,我们手里有真实喜好 like,可以在测试时检查模型有没有学对。
"""
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# 公共数据目录 ../data,多个项目共用,不用重复下载
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 模型的输入特征,全部是类别特征
FEATURES = ["user_id", "gender", "age", "occupation", "movie_id", "genre"]


PAGE_SIZE = 10  # 一页展示 10 部电影
# 第 1~10 位被用户看到的概率。这是模拟用的 "标准答案",模型并不知道
SEEN_PROB = np.array([1.0, 0.8, 0.65, 0.53, 0.43, 0.35, 0.29, 0.24, 0.20, 0.17])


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


def simulate_clicks(df):
    """模拟展示位置和点击。df 必须已经打乱。"""
    # 1. 每个用户的电影,每 10 部一页
    page = df.groupby("user_id").cumcount() // PAGE_SIZE
    # 2. 旧系统按热度(被评分的次数)排序。热度相同时按原来的顺序
    popularity = df.groupby("movie_id")["like"].transform("size")
    df["position"] = popularity.groupby([df["user_id"], page]).rank(
        method="first", ascending=False).astype(int) - 1  # 0 表示第 1 位
    # 3. 点击 = 看到了 且 喜欢
    seen = np.random.default_rng(42).random(len(df)) < SEEN_PROB[df["position"]]
    df["click"] = (seen & (df["like"] == 1)).astype(int)
    return df


def load_data():
    """返回训练集、验证集、测试集,以及每个特征的取值个数。"""
    download()

    # 1. 读取三张表,拼成一张大表
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    users = read_file("users", ["user_id", "gender", "age", "occupation", "zip"])
    movies = read_file("movies", ["movie_id", "title", "genres"])
    df = ratings.merge(users, on="user_id").merge(movies, on="movie_id")

    # 2. 一部电影可能有多个类型,如 "Action|Comedy",为了简单只取第一个
    df["genre"] = df["genres"].str.split("|").str[0]

    # 3. 把每个特征的取值编号成 0, 1, 2, ...,这样才能查表
    feature_sizes = []
    for name in FEATURES:
        df[name] = df[name].astype("category").cat.codes
        feature_sizes.append(int(df[name].max()) + 1)

    # 4. 构造标签
    df["like"] = (df["rating"] >= 4).astype(int)

    # 5. 打乱后按 8:1:1 切分(random_state 固定,保证每次切分结果相同)
    df = df.sample(frac=1, random_state=42)
    df = simulate_clicks(df)
    n = len(df)
    train = df[:int(n * 0.8)]
    valid = df[int(n * 0.8):int(n * 0.9)]
    test = df[int(n * 0.9):]
    return train, valid, test, feature_sizes


def to_tensors(df):
    """把表格转成张量:特征 x、位置 position、点击 click、真实喜好 like。"""
    x = torch.tensor(df[FEATURES].values, dtype=torch.long)   # [样本数, 6]
    position = torch.tensor(df["position"].values)               # [样本数],0~9
    click = torch.tensor(df["click"].values, dtype=torch.float32)  # [样本数]
    like = torch.tensor(df["like"].values, dtype=torch.float32)    # [样本数]
    return x, position, click, like


if __name__ == "__main__":
    train, valid, test, feature_sizes = load_data()
    print("样本数(训练/验证/测试):", len(train), len(valid), len(test))
    print("每个特征的取值个数:", dict(zip(FEATURES, feature_sizes)))
    print("每个位置的真实喜欢率和点击率:")
    print(train.groupby("position")[["like", "click"]].mean().round(3))
