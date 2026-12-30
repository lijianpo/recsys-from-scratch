"""第 1 步:读取并处理 MovieLens-1M 数据集。

原始数据是 100 万条 "用户给电影打分(1~5 分)" 的记录。
精排任务:预测用户是否喜欢这部电影(评分 >= 4 为 1,否则为 0)。
PFD 需要 "优势特征"(privileged features):效果好,但线上来不及算或拿不到,只能在训练时使用。
这里把用户和电影的交叉统计当作优势特征,如 "这个用户对这种类型的喜欢率":
粗排要在几毫秒内给上万个候选打分,给每个 "用户 x 候选" 查交叉统计来不及。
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
# 优势特征:名字 -> 按哪些列分组统计喜欢率。都是用户和电影的交叉统计
STATISTICS = {
    "user_genre_rate": ["user_id", "genre"],   # 这个用户对这种类型的喜欢率
    "gender_movie_rate": ["gender", "movie_id"],  # 同性别的人对这部电影的喜欢率
    "age_movie_rate": ["age", "movie_id"],     # 同年龄段的人对这部电影的喜欢率
}
PRIVILEGED = list(STATISTICS)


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


def like_rate(history, df, keys):
    """在 history 中统计每组(如每个用户)的喜欢率,再查给 df 的每一行。

    样本很少的组不可靠(只看过 1 部且喜欢,喜欢率就是 100%),所以加上 10 条 "平均水平" 的假样本。
    """
    mean = history["like"].mean()
    group = history.groupby(keys)["like"].agg(["sum", "count"]).reset_index()
    group["rate"] = (group["sum"] + 10 * mean) / (group["count"] + 10)
    rate = df[keys].merge(group[keys + ["rate"]], on=keys, how="left")["rate"]
    return rate.fillna(mean).values  # [样本数]


def add_statistics(train, others):
    """给训练集和其他数据集加上优势特征。

    训练集不能直接用自己的标签统计,否则每条样本的特征里就藏着它自己的答案(标签泄漏)。
    做法:把训练集分成 5 份,每一份的特征用另外 4 份来统计。
    """
    train = train.copy()
    fold = np.arange(len(train)) % 5
    for name, keys in STATISTICS.items():
        values = np.zeros(len(train))
        for k in range(5):
            values[fold == k] = like_rate(train[fold != k], train[fold == k], keys)
        train[name] = values
    # 验证集和测试集:直接用整个训练集统计
    others = [df.assign(**{name: like_rate(train, df, keys) for name, keys in STATISTICS.items()})
              for df in others]
    return train, *others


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
    n = len(df)
    train = df[:int(n * 0.8)]
    valid = df[int(n * 0.8):int(n * 0.9)]
    test = df[int(n * 0.9):]

    # 6. 加上优势特征
    train, valid, test = add_statistics(train, [valid, test])
    return train, valid, test, feature_sizes


def to_tensors(df):
    """把表格转成张量:普通特征 x、优势特征 p 和标签 y。"""
    x = torch.tensor(df[FEATURES].values, dtype=torch.long)   # [样本数, 6]
    y = torch.tensor(df["like"].values, dtype=torch.float32)  # [样本数]
    p = torch.tensor(df[PRIVILEGED].values, dtype=torch.float32)  # [样本数, 3]
    return x, p, y


if __name__ == "__main__":
    train, valid, test, feature_sizes = load_data()
    print("样本数(训练/验证/测试):", len(train), len(valid), len(test))
    print("每个特征的取值个数:", dict(zip(FEATURES, feature_sizes)))
    print("正样本比例:", round(train["like"].mean(), 4))
    print(train[PRIVILEGED + ["like"]].head())
