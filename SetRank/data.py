"""第 1 步:准备重排的数据。

    每个用户的评分按时间排序,前一半 -> 训练精排模型
                              后一半 -> 每 20 部组成一个列表,由精排模型打分并排序
    每个用户的最后一个列表 -> 测试,倒数第二个 -> 验证,其余 -> 训练

点击是模拟的。MovieLens 中用户给电影打几分,和列表里还有什么无关,重排学不到东西。
所以假设用户会 "腻":刚看过的 3 部和这一部越像,越不想点。
    点击概率 = 兴趣 x (1 - 0.8 x 和前 3 部的平均相似度)
训练时只能用点击,和真实系统一样;因为是模拟的,测试时可以算出新的顺序会有多少点击。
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

LIST_SIZE = 20  # 一个列表有 20 部电影
TOP_K = 10      # 重排的目标:让前 10 部的点击最多
RECENT = 3      # 用户还记得最近看过的 3 部
TIRED = 0.8     # 腻的程度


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


def click_prob(like, genre):
    """模拟用户:从上往下看,返回每部电影被点击的概率。这是 "标准答案",模型并不知道。

    like:[B, 20],genre:[B, 20, 18],都按展示顺序排列,B 是列表数。
    """
    similarity = genre @ genre.transpose(1, 2)     # 两两相似度 [B, 20, 20]
    tired = torch.zeros_like(like)                 # 第 1 部前面没有电影,不会腻
    for i in range(1, LIST_SIZE):
        tired[:, i] = similarity[:, i, max(0, i - RECENT):i].mean(dim=1)
    interest = 0.1 + 0.7 * like                    # 喜欢 0.8,不喜欢 0.1
    return interest * (1 - TIRED * tired)


def online_clicks(data, order):
    """模拟上线:按新的顺序 order [B, 20] 展示,返回前 10 部的平均点击数。"""
    like = data["like"].gather(1, order)
    genre = data["genre"].gather(1, order.unsqueeze(2).expand_as(data["genre"]))
    return click_prob(like, genre)[:, :TOP_K].sum(dim=1).mean().item()


def make_lists(rows, noise, df, score, features, genres, generator):
    """rows:[列表数, 20],每个列表的电影在表格中的行号。排好序,并模拟点击。"""
    # 训练数据来自线上日志,线上会加一点随机,让模型见过不同的排法
    noisy_score = score[rows] + noise * torch.randn(rows.shape, generator=generator)
    rows = rows.gather(1, noisy_score.argsort(dim=1, descending=True))

    movie = torch.tensor(df["movie"].values)[rows]                      # [列表数, 20]
    like = torch.tensor(df["like"].values, dtype=torch.float32)[rows]   # [列表数, 20]
    prob = click_prob(like, genres[movie])
    click = (torch.rand(prob.shape, generator=generator) < prob).float()
    return {"x": features[rows],       # 模型的输入 [列表数, 20, 51]
            "score": score[rows],      # 精排分数 [列表数, 20]
            "genre": genres[movie],    # 类型向量 [列表数, 20, 18]
            "click": click,            # 点击,训练用 [列表数, 20]
            "like": like,              # 真实喜好,只在模拟上线时用 [列表数, 20]
            "movie": movie}


def load_data():
    """返回训练集、验证集、测试集和电影名。"""
    df, genres, titles, feature_sizes = load_ratings()
    df, score, hidden = add_ranking_score(df, feature_sizes)

    # 1. 每 20 部组成一个列表,不足 20 的丢掉
    train_rows, valid_rows, test_rows = [], [], []
    for index in df.groupby("user_id").indices.values():
        count = len(index) // LIST_SIZE
        lists = [index[i * LIST_SIZE:(i + 1) * LIST_SIZE] for i in range(count)]
        test_rows += lists[-1:]
        valid_rows += lists[-2:-1]
        train_rows += lists[:-2]
    train_rows = torch.tensor(np.array(train_rows))    # [列表数, 20]
    valid_rows = torch.tensor(np.array(valid_rows))
    test_rows = torch.tensor(np.array(test_rows))

    # 2. 每部电影的特征:精排的隐藏向量 32 + 精排分数 1 + 类型 18 = 51 个数,再做标准化
    movie = torch.tensor(df["movie"].values)
    features = torch.cat([hidden, score.unsqueeze(1), genres[movie]], dim=1)
    train_features = features[train_rows.flatten()]
    features = (features - train_features.mean(dim=0)) / (train_features.std(dim=0) + 1e-6)

    # 3. 模拟点击。测试时按精排的顺序输入,不加随机
    others = (df, score, features, genres, torch.Generator().manual_seed(42))
    train = make_lists(train_rows, 0.5, *others)
    valid = make_lists(valid_rows, 0.5, *others)
    test = make_lists(test_rows, 0.0, *others)
    return train, valid, test, titles


if __name__ == "__main__":
    train, valid, test, titles = load_data()
    print("列表数(训练/验证/测试):", len(train["x"]), len(valid["x"]), len(test["x"]))
    print("输入 x 的形状:", list(train["x"].shape))
    print("平均每个列表的点击数:", round(train["click"].sum(dim=1).mean().item(), 2))
    print("第一个测试列表的前 5 部:")
    for i in range(5):
        print(f"  精排分数 {test['score'][0, i]:.2f}  喜欢 {int(test['like'][0, i])}  "
              f"点击 {int(test['click'][0, i])}  {titles[test['movie'][0, i]]}")
