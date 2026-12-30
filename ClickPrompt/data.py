"""第 1 步:读取并处理 MovieLens-1M 数据集。

精排任务:预测用户是否喜欢这部电影(评分 >= 4 为 1,否则为 0)。和 DeepFM 等目录完全相同。
ClickPrompt 额外需要文字特征,用论文的 "字段名 is 字段值" 模板,例如:
    user id is 12. gender is female. age is 25-34. occupation is programmer.
    movie title is toy story (1995). genre is animation, children's, comedy.
"""
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch
from transformers import BertTokenizer

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# 公共数据目录 ../data,多个项目共用,不用重复下载
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# 预训练语言模型 BERT-tiny(2 层,约 440 万参数),也放在公共数据目录
BERT_DIR = DATA_DIR / "bert-tiny"

# 年龄和职业在数据中是编号,换成文字后语言模型才能理解(含义来自数据集的 README)
AGES = {1: "under 18", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56+"}
OCCUPATIONS = ["other", "academic/educator", "artist", "clerical/admin", "college/grad student",
               "customer service", "doctor/health care", "executive/managerial", "farmer",
               "homemaker", "K-12 student", "lawyer", "programmer", "retired", "sales/marketing",
               "scientist", "self-employed", "technician/engineer", "tradesman/craftsman",
               "unemployed", "writer"]

# 模型的输入特征,全部是类别特征
FEATURES = ["user_id", "gender", "age", "occupation", "movie_id", "genre"]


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

    # 3. 文字特征。用户和电影分开写:用户的文字只有 6040 种,电影只有 3706 种,各分词一次就够了
    #    [CLS] 和 [SEP] 是 BERT 要求的开头和结尾标记
    df["user_text"] = ("[CLS] user id is " + df["user_id"].astype(str)
                       + ". gender is " + df["gender"].map({"F": "female", "M": "male"})
                       + ". age is " + df["age"].map(AGES)
                       + ". occupation is " + df["occupation"].map(dict(enumerate(OCCUPATIONS))) + ".")
    df["movie_text"] = ("movie title is " + df["title"]
                        + ". genre is " + df["genres"].str.replace("|", ", ") + ". [SEP]")

    # 4. 把每个特征的取值编号成 0, 1, 2, ...,这样才能查表
    feature_sizes = []
    for name in FEATURES:
        df[name] = df[name].astype("category").cat.codes
        feature_sizes.append(int(df[name].max()) + 1)

    # 5. 构造标签
    df["like"] = (df["rating"] >= 4).astype(int)

    # 6. 打乱后按 8:1:1 切分(random_state 固定,保证每次切分结果相同)
    df = df.sample(frac=1, random_state=42)
    n = len(df)
    train = df[:int(n * 0.8)]
    valid = df[int(n * 0.8):int(n * 0.9)]
    test = df[int(n * 0.9):]

    # 7. 分词:第 i 行是编号为 i 的用户(电影)的文字
    tokenizer = BertTokenizer.from_pretrained(BERT_DIR)
    user_tokens = tokenize(tokenizer, df.groupby("user_id")["user_text"].first())
    movie_tokens = tokenize(tokenizer, df.groupby("movie_id")["movie_text"].first())
    return train, valid, test, feature_sizes, (user_tokens, movie_tokens)


def tokenize(tokenizer, texts):
    """把文字切成词并换成编号,补齐成一样长。填充的编号是 0。"""
    return tokenizer(list(texts), add_special_tokens=False, padding=True,
                     return_tensors="pt")["input_ids"]


def text_tokens(x, texts):
    """一条样本的文字 = 用户的文字 + 电影的文字。x[:, 0] 是用户编号,x[:, 4] 是电影编号。"""
    user_tokens, movie_tokens = texts
    return torch.cat([user_tokens[x[:, 0]], movie_tokens[x[:, 4]]], dim=1)  # [B, 文字长度]


def to_tensors(df):
    """把表格转成张量:特征 x 和标签 y。"""
    x = torch.tensor(df[FEATURES].values, dtype=torch.long)   # [样本数, 6]
    y = torch.tensor(df["like"].values, dtype=torch.float32)  # [样本数]
    return x, y


if __name__ == "__main__":
    train, valid, test, feature_sizes, texts = load_data()
    print("样本数(训练/验证/测试):", len(train), len(valid), len(test))
    print("每个特征的取值个数:", dict(zip(FEATURES, feature_sizes)))
    x, _ = to_tensors(train[:1])
    tokens = text_tokens(x, texts)[0]
    print("第一条样本的文字:", BertTokenizer.from_pretrained(BERT_DIR).decode(tokens[tokens > 0]))
