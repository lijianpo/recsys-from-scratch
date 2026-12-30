"""第 1 步:读取并处理 MovieLens-1M 数据集。

原始数据是 100 万条 "用户给电影打分(1~5 分)" 的记录。
精排任务:预测用户是否喜欢这部电影(评分 >= 4 为 1,否则为 0)。
"""
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# 公共数据目录 ../data,多个项目共用,不用重复下载
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Deep 部分的输入:原始特征,全部是类别特征
DEEP_FEATURES = ["user_id", "gender", "age", "occupation", "movie_id", "genre"]
# 交叉特征:把两个特征拼成一个新特征,如 "女性 且 动画片"
CROSS_FEATURES = [("user_id", "genre"), ("gender", "genre"), ("age", "genre")]
# Wide 部分的输入:原始特征 + 交叉特征
WIDE_FEATURES = DEEP_FEATURES + [f"{a}_x_{b}" for a, b in CROSS_FEATURES]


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

    # 2. 一部电影可能有多个类型,如 "Action|Comedy",为了简单只取第一个
    df["genre"] = df["genres"].str.split("|").str[0]

    # 3. 构造交叉特征,如 gender="F"、genre="Animation" -> "F_Animation"
    for a, b in CROSS_FEATURES:
        df[f"{a}_x_{b}"] = df[a].astype(str) + "_" + df[b]

    # 4. 把每个特征的取值编号成 0, 1, 2, ...,这样才能查表
    feature_sizes = {}
    for name in WIDE_FEATURES:
        df[name] = df[name].astype("category").cat.codes
        feature_sizes[name] = int(df[name].max()) + 1

    # 5. 构造标签
    df["like"] = (df["rating"] >= 4).astype(int)

    # 6. 打乱后按 8:1:1 切分(random_state 固定,保证每次切分结果相同)
    df = df.sample(frac=1, random_state=42)
    n = len(df)
    train = df[:int(n * 0.8)]
    valid = df[int(n * 0.8):int(n * 0.9)]
    test = df[int(n * 0.9):]
    return train, valid, test, feature_sizes


def to_tensors(df):
    """把表格转成张量:Wide 的输入、Deep 的输入、标签。"""
    wide_x = torch.tensor(df[WIDE_FEATURES].values, dtype=torch.long)  # [样本数, 9]
    deep_x = torch.tensor(df[DEEP_FEATURES].values, dtype=torch.long)  # [样本数, 6]
    y = torch.tensor(df["like"].values, dtype=torch.float32)           # [样本数]
    return wide_x, deep_x, y


def make_loader(df, batch_size=2048, shuffle=False):
    """每次取出一批 (wide_x, deep_x, y)。"""
    return DataLoader(TensorDataset(*to_tensors(df)), batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    train, valid, test, feature_sizes = load_data()
    print("样本数(训练/验证/测试):", len(train), len(valid), len(test))
    print("每个特征的取值个数:", feature_sizes)
    print("正样本比例:", round(train["like"].mean(), 4))
