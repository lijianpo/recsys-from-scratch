"""第 1 步:下载并处理 MovieLens-1M 数据集。

原始数据是 100 万条 "用户给电影打分(1~5 分)" 的记录。
两个任务:
    like:喜欢(评分 >= 4)
    love:非常喜欢(评分 == 5)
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

# 模型的输入特征,全部是类别特征
FEATURES = ["user_id", "gender", "age", "occupation", "movie_id", "genre", "domain"]
# 四个场景(domain)。MovieLens 没有场景信息,我们按电影的类型模拟视频 App 中的四个频道
DOMAINS = ["动作频道", "喜剧频道", "剧情频道", "其他频道"]
# 两个任务的标签
TASKS = ["like", "love"]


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

    #    场景:动作片 -> 0,喜剧片 -> 1,剧情片 -> 2,其他 -> 3
    df["domain"] = df["genre"].map({"Action": 0, "Comedy": 1, "Drama": 2}).fillna(3).astype(int)

    # 3. 把每个特征的取值编号成 0, 1, 2, ...,这样才能查 Embedding 表
    feature_sizes = []
    for name in FEATURES:
        df[name] = df[name].astype("category").cat.codes
        feature_sizes.append(df[name].max() + 1)

    # 4. 构造两个任务的标签
    df["like"] = (df["rating"] >= 4).astype(int)
    df["love"] = (df["rating"] == 5).astype(int)

    # 5. 打乱后按 8:1:1 切分(random_state 固定,保证每次切分结果相同)
    df = df.sample(frac=1, random_state=42)
    n = len(df)
    train = df[:int(n * 0.8)]
    valid = df[int(n * 0.8):int(n * 0.9)]
    test = df[int(n * 0.9):]
    return train, valid, test, feature_sizes


def make_loader(df, batch_size=2048, shuffle=False):
    """把表格转成 PyTorch 的 DataLoader,每次取出一批 (x, y)。"""
    x = torch.tensor(df[FEATURES].values, dtype=torch.long)   # [样本数, 特征数]
    y = torch.tensor(df[TASKS].values, dtype=torch.float32)   # [样本数, 任务数]
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


if __name__ == "__main__":
    train, valid, test, feature_sizes = load_data()
    print("样本数:", len(train), len(valid), len(test))
    print("每个特征的取值个数:", dict(zip(FEATURES, map(int, feature_sizes))))
    print("每个场景的样本数和正样本比例:")
    for i, name in enumerate(DOMAINS):
        part = train[train["domain"] == i]
        print(f"  {name}: {len(part)} 条, like {part['like'].mean():.3f}, love {part['love'].mean():.3f}")
    print(train[FEATURES + TASKS].head())
