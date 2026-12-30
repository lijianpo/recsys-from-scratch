"""第 1 步:读取并处理 MovieLens-1M 数据集。

召回的目标:从全部电影中,为用户找出他可能喜欢的几十部。
我们把 "评分 >= 4" 当作用户喜欢这部电影(正样本)。

每个用户喜欢的电影按时间排序后这样切分:
    最后 1 部 -> 测试集,倒数第 2 部 -> 验证集,其余 -> 训练集
也就是用用户过去的行为,预测他接下来喜欢什么。和 DSSM 目录完全相同。
和 DSSM 的区别:电影多了一个特征 "年代"(例如 1990 年代)。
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

USER_FEATURES = ["user_id", "gender", "age", "occupation"]  # 这个项目没有用到
MOVIE_FEATURES = ["movie_id", "genre", "decade"]            # 电影编号和附加信息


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


def encode(df, features):
    """把每个特征的取值编号成 0, 1, 2, ...,返回 [行数, 特征数] 的张量。"""
    codes = df[features].apply(lambda col: col.astype("category").cat.codes)
    return torch.tensor(codes.values, dtype=torch.long)


def load_data():
    download()
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    users = read_file("users", ["user_id", "gender", "age", "occupation", "zip"])
    movies = read_file("movies", ["movie_id", "title", "genres"])
    movies["genre"] = movies["genres"].str.split("|").str[0]  # 为了简单,只取第一个类型
    movies["decade"] = movies["title"].str[-5:-1].astype(int) // 10  # "Toy Story (1995)" -> 199

    # 1. 特征表:第 i 行就是第 i 个用户(电影)的全部特征
    user_x = encode(users, USER_FEATURES)     # [用户数, 4]
    movie_x = encode(movies, MOVIE_FEATURES)  # [电影数, 3]

    # 2. 正样本:只保留评分 >= 4 的记录,按时间排序
    likes = ratings[ratings["rating"] >= 4].sort_values("time", kind="stable")
    # 把原始 id 换成特征表中的行号
    user_row = {user_id: i for i, user_id in enumerate(users["user_id"])}
    movie_row = {movie_id: i for i, movie_id in enumerate(movies["movie_id"])}
    likes["user"] = likes["user_id"].map(user_row)
    likes["movie"] = likes["movie_id"].map(movie_row)

    # 3. 切分:order 是从后往前数的序号,0 表示该用户最后喜欢的那一部
    order = likes.groupby("user").cumcount(ascending=False)
    order = torch.tensor(order.values)
    pairs = torch.tensor(likes[["user", "movie"]].values)  # 每行是 (用户行号, 电影行号)
    train, valid, test = pairs[order >= 2], pairs[order == 1], pairs[order == 0]
    return user_x, movie_x, train, valid, test, movies


if __name__ == "__main__":
    user_x, movie_x, train, valid, test, movies = load_data()
    print("用户数:", len(user_x), " 电影数:", len(movie_x))
    print("正样本数(训练/验证/测试):", len(train), len(valid), len(test))
    print("训练样本示例 (用户行号, 电影行号):", train[:3].tolist())
