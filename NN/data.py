"""第 1 步:读取并处理 MovieLens-1M 数据集。

原始数据是 100 万条 "用户给电影打分(1~5 分)" 的记录。
精排任务:预测用户是否喜欢这部电影。
    评分 4、5 -> 喜欢(1)
    评分 1、2 -> 不喜欢(0)
    评分 3   -> 态度中立,说不清喜不喜欢,默认去掉(很多论文也这样做)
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

# 模型的输入特征,全部是类别特征
FEATURES = ["user_id", "gender", "age", "occupation", "movie_id", "year"]

# 是否去掉评分为 3 的样本。改成 False 后,任务定义就和 DeepFM 等其他目录相同
DROP_NEUTRAL = True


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
    """返回训练集、验证集、测试集,以及每个特征的取值个数。"""
    download()

    # 1. 读取三张表,拼成一张大表
    ratings = read_file("ratings", ["user_id", "movie_id", "rating", "time"])
    users = read_file("users", ["user_id", "gender", "age", "occupation", "zip"])
    movies = read_file("movies", ["movie_id", "title", "genres"])
    df = ratings.merge(users, on="user_id").merge(movies, on="movie_id")

    # 2. 上映年份:从电影名中取出,如 "Toy Story (1995)" -> "1995"
    df["year"] = df["title"].str[-5:-1]

    # 3. 把每个特征的取值编号成 0, 1, 2, ...,这样才能查表
    feature_sizes = []
    for name in FEATURES:
        df[name] = df[name].astype("category").cat.codes
        feature_sizes.append(int(df[name].max()) + 1)

    # 4. 构造标签
    df["like"] = (df["rating"] >= 4).astype(int)

    # 5. 电影类型:一部电影可能有多个类型,每个类型占一列,属于该类型就是 1,否则是 0
    genres = df["genres"].str.get_dummies(sep="|")  # [样本数, 18]
    df[genres.columns] = genres

    # 6. 打乱后按 8:1:1 切分(random_state 固定,保证每次切分结果相同)
    df = df.sample(frac=1, random_state=42)
    n = len(df)
    train = df[:int(n * 0.8)]
    valid = df[int(n * 0.8):int(n * 0.9)]
    test = df[int(n * 0.9):]  # 测试集保留全部样本,test.py 中会分别计算两种 AUC
    if DROP_NEUTRAL:
        train = train[train["rating"] != 3]
        valid = valid[valid["rating"] != 3]
    return train, valid, test, feature_sizes, list(genres.columns)


def to_tensors(df, genre_names):
    """把表格转成张量:特征 x、电影类型 genres、标签 y。"""
    x = torch.tensor(df[FEATURES].values, dtype=torch.long)            # [样本数, 6]
    genres = torch.tensor(df[genre_names].values, dtype=torch.float32)  # [样本数, 18]
    y = torch.tensor(df["like"].values, dtype=torch.float32)           # [样本数]
    return x, genres, y


if __name__ == "__main__":
    train, valid, test, feature_sizes, genre_names = load_data()
    print("样本数(训练/验证/测试):", len(train), len(valid), len(test))
    print("每个特征的取值个数:", dict(zip(FEATURES, feature_sizes)))
    print("电影类型:", genre_names)
    print("正样本比例:", round(train["like"].mean(), 4))
