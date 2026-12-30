"""第 1 步:读取并处理 MovieLens-1M 数据集。

召回的目标:从全部电影中,为用户找出他可能喜欢的几十部。
我们把 "评分 >= 4" 当作用户喜欢这部电影(正样本)。

每个用户喜欢的电影按时间排序后这样切分:
    最后 1 部 -> 测试集,倒数第 2 部 -> 验证集,其余 -> 训练集
也就是用用户过去的行为,预测他接下来喜欢什么。切分方式和 DSSM 目录完全相同。

和 DSSM 的区别:多了一个输入 "历史",即用户在这之前喜欢过的最近 50 部电影。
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

# 不使用 user_id:用户的兴趣完全由历史来表达,所以新用户只要看过几部电影就能推荐
USER_FEATURES = ["gender", "age", "occupation"]
HISTORY_LEN = 50  # 历史序列的长度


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


def build_history(likes):
    """为每条正样本找出:用户在这之前喜欢过的最近 50 部电影。

    likes 必须已经按时间排好序。不足 50 部时在前面补 0,所以最右边总是最近的一部:
        [0, 0, ..., 0, 电影 A, 电影 B, 电影 C(最近)]
    """
    history = np.zeros((len(likes), HISTORY_LEN), dtype=np.int64)
    watched = {}  # 用户 -> 到目前为止喜欢过的电影
    for i, (user, movie) in enumerate(zip(likes["user"], likes["movie"])):
        recent = watched.setdefault(user, [])[-HISTORY_LEN:]
        if recent:
            history[i, -len(recent):] = recent
        watched[user].append(movie)  # 先记录历史,再加入当前电影,避免泄漏答案
    return history


def load_data():
    download()
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    users = read_file("users", ["user_id", "gender", "age", "occupation", "zip"])
    movies = read_file("movies", ["movie_id", "title", "genres"])
    movies["genre"] = movies["genres"].str.split("|").str[0]  # 为了简单,只取第一个类型

    # 1. 特征表:user_x 的第 i 行是第 i 个用户的特征;genre 的第 i 个数是第 i 部电影的类型
    codes = users[USER_FEATURES].apply(lambda col: col.astype("category").cat.codes)
    user_x = torch.tensor(codes.values, dtype=torch.long)  # [用户数, 3]
    # 电影编号从 1 开始,0 留给 "填充"
    genre = torch.tensor([0] + (movies["genre"].astype("category").cat.codes + 1).tolist())  # [电影数 + 1]
    titles = ["(填充)"] + (movies["title"] + " | " + movies["genres"]).tolist()

    # 2. 正样本:只保留评分 >= 4 的记录,按时间排序,并把原始 id 换成编号
    likes = ratings[ratings["rating"] >= 4].sort_values("time", kind="stable")
    likes["user"] = likes["user_id"].map({user_id: i for i, user_id in enumerate(users["user_id"])})
    likes["movie"] = likes["movie_id"].map({movie_id: i for i, movie_id in enumerate(movies["movie_id"], start=1)})

    # 3. 每条样本 = (用户编号, 历史, 目标电影)
    user = torch.tensor(likes["user"].values)      # [样本数]
    history = torch.tensor(build_history(likes))   # [样本数, 50]
    movie = torch.tensor(likes["movie"].values)    # [样本数]

    # 4. 切分:order 是从后往前数的序号,0 表示该用户最后喜欢的那一部
    order = torch.tensor(likes.groupby("user").cumcount(ascending=False).values)
    train, valid, test = [(user[p], history[p], movie[p])
                          for p in (order >= 2, order == 1, order == 0)]
    return user_x, genre, train, valid, test, titles


if __name__ == "__main__":
    user_x, genre, train, valid, test, titles = load_data()
    print("用户数:", len(user_x), " 电影数:", len(genre) - 1)
    print("正样本数(训练/验证/测试):", len(train[0]), len(valid[0]), len(test[0]))
    user, history, movie = test
    print("测试集第 1 条样本,最近的 5 部历史:")
    for i in history[0, -5:].tolist():
        print("  ", titles[i])
    print("要预测的电影:", titles[movie[0]])
