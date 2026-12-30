"""第 1 步:读取并处理 MovieLens-1M 数据集。

精排任务:预测用户是否喜欢这部电影(评分 >= 4 为 1,否则为 0)。
TransAct 比 DIN 多一个输入:历史中既有喜欢的电影也有不喜欢的,所以要告诉模型每次的 "动作"。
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

USER_FEATURES = ["user_id", "gender", "age", "occupation"]
HISTORY_LEN = 20  # 历史序列的长度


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


def build_history(df):
    """为每条样本找出:用户在这次打分之前,最近看过的 20 部电影,以及对应的动作。

    动作:1 不喜欢,2 喜欢。第 0 个是最近的一次。不足 20 部时,后面用 0 填充。
    df 必须已经按时间排好序。
    """
    history = np.zeros((len(df), HISTORY_LEN), dtype=np.int64)
    action = np.zeros((len(df), HISTORY_LEN), dtype=np.int64)
    watched = {}  # 用户 -> 到目前为止的 (电影, 动作) 列表
    for i, (user, movie, like) in enumerate(zip(df["user_id"], df["movie"], df["like"])):
        recent = watched.setdefault(user, [])[-HISTORY_LEN:][::-1]  # 倒过来,最近的排最前
        history[i, :len(recent)] = [m for m, a in recent]
        action[i, :len(recent)] = [a for m, a in recent]
        watched[user].append((movie, like + 1))  # 先记录历史,再加入当前电影,避免泄漏答案
    return history, action


def load_data():
    download()
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    users = read_file("users", ["user_id", "gender", "age", "occupation", "zip"])
    movies = read_file("movies", ["movie_id", "title", "genres"])

    # 1. 电影编号从 1 开始,0 留给 "填充"
    movies["movie"] = range(1, len(movies) + 1)
    movies["genre"] = movies["genres"].str.split("|").str[0]  # 为了简单,只取第一个类型
    genre_codes = movies["genre"].astype("category").cat.codes + 1
    movie_genre = torch.tensor([0] + genre_codes.tolist())    # 第 i 部电影的类型编号
    titles = ["(填充)"] + movies["title"].tolist()             # 第 i 部电影的名字

    # 2. 拼成一张大表,按时间排序,并构造标签
    df = ratings.merge(users, on="user_id").merge(movies, on="movie_id")
    df = df.sort_values(["user_id", "time"], kind="stable")
    df["like"] = (df["rating"] >= 4).astype(int)

    # 3. 构造历史序列,并把用户特征编号成 0, 1, 2, ...
    history, action = [torch.tensor(h) for h in build_history(df)]     # 都是 [样本数, 20]
    for name in USER_FEATURES:
        df[name] = df[name].astype("category").cat.codes
    user_x = torch.tensor(df[USER_FEATURES].values, dtype=torch.long)  # [样本数, 4]
    movie = torch.tensor(df["movie"].values)                    # [样本数]
    y = torch.tensor(df["like"].values, dtype=torch.float32)    # [样本数]

    # 4. 每个用户按时间切分:前 80% 训练,中间 10% 验证,最后 10% 测试
    group = df.groupby("user_id")["movie"]
    position = torch.tensor((group.cumcount() / group.transform("size")).values)
    parts = [position < 0.8, (position >= 0.8) & (position < 0.9), position >= 0.9]
    train, valid, test = [(user_x[p], movie[p], history[p], action[p], y[p]) for p in parts]

    user_sizes = (user_x.max(dim=0).values + 1).tolist()  # 每个用户特征的取值个数
    return train, valid, test, user_sizes, movie_genre, titles


if __name__ == "__main__":
    train, valid, test, user_sizes, movie_genre, titles = load_data()
    print("样本数(训练/验证/测试):", len(train[4]), len(valid[4]), len(test[4]))
    print("用户特征的取值个数:", dict(zip(USER_FEATURES, user_sizes)))
    _, movie, history, action, y = train
    print("第 30 条样本  候选电影:", titles[movie[30]], " 是否喜欢:", int(y[30]))
    print("历史:", [(titles[m], "喜欢" if a == 2 else "不喜欢")
                    for m, a in zip(history[30].tolist(), action[30].tolist()) if m > 0])
