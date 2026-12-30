"""统一读取 MovieLens。外部使用原始电影 ID，张量里使用从 0 开始的行号。"""

import csv
from io import BytesIO
from typing import NamedTuple

import pandas as pd
import torch

from DeepFM.data import download
from stages.common import ROOT


def read_table(name, columns):
    # 先将双冒号替换为单字节分隔符，pandas 就可以使用速度较快的 C 解析器。
    raw = (ROOT / "data" / "ml-1m" / f"{name}.dat").read_bytes()
    return pd.read_csv(
        BytesIO(raw.replace(b"::", b"\t")),
        sep="\t",
        names=columns,
        encoding="latin-1",
        quoting=csv.QUOTE_NONE,
    )


def split_ratings(ratings, split="temporal"):
    """按用户大致切成 8/1/1。同一秒的评分放在同一段，避免跨边界泄漏。"""
    if split == "random":
        rows = ratings.sample(frac=1, random_state=42)
        n = len(rows)
        return rows[: int(0.8 * n)], rows[int(0.8 * n) : int(0.9 * n)], rows[int(0.9 * n) :]
    if split != "temporal":
        raise ValueError("split 只能是 temporal 或 random")
    rows = ratings.sort_values(["user", "time"], kind="stable")
    group = rows.groupby("user").time
    # 分位点落在同一秒的一组内时，将整组放在较早的一段。
    rank = group.rank(method="min") - 1
    progress = rank / group.transform("size")
    return rows[progress < 0.8], rows[(progress >= 0.8) & (progress < 0.9)], rows[progress >= 0.9]


class Queries(NamedTuple):
    user: torch.Tensor  # [B]
    history: torch.Tensor  # [B, L] 最近的高分电影，左侧 -1 补齐
    seen: torch.Tensor  # [B, 电影数] 过去评过分的电影，包括低分
    target: torch.Tensor  # [B] 在本段中第一部评分 >= 4 的电影


class MovieLens:
    def __init__(self, split="temporal"):
        download()
        users = read_table("users", ["id", "gender", "age", "job", "zip"])
        movies = read_table("movies", ["id", "title", "genres"])
        rows = read_table("ratings", ["user", "movie", "rating", "time"])
        rows["user"] = pd.Index(users.id).get_indexer(rows.user)
        rows["movie"] = pd.Index(movies.id).get_indexer(rows.movie)
        self.train, self.valid, self.test = split_ratings(rows, split)
        self.users, self.movies = users, movies
        self.n_users, self.n_movies = len(users), len(movies)
        self.genres = torch.tensor(movies.genres.str.get_dummies("|").values, dtype=torch.float32)

        # 精排使用全部用户属性和影片的第一种类型，重排使用全部类型 [电影数, 类型数]。
        attrs = users[["id", "gender", "age", "job"]]
        self.user_x = torch.tensor(attrs.apply(lambda s: pd.factorize(s)[0]).values)  # [用户数, 4]
        genre = torch.tensor(pd.factorize(movies.genres.str.split("|").str[0])[0])  # [电影数]
        self.movie_x = torch.stack([torch.arange(len(movies)), genre], dim=1)  # [电影数, 2]
        self.sizes = (self.user_x.amax(0) + 1).tolist() + (self.movie_x.amax(0) + 1).tolist()

    def features(self, user, movie):
        return torch.cat([self.user_x[user], self.movie_x[movie]], dim=-1)  # [..., 6]

    def examples(self, rows):
        user = torch.tensor(rows.user.to_numpy(copy=True))  # [N]
        movie = torch.tensor(rows.movie.to_numpy(copy=True))  # [N]
        label = torch.tensor(rows.rating.to_numpy(copy=True) >= 4, dtype=torch.float32)  # [N]
        return self.features(user, movie), label  # [N, 6]，[N]

    def queries(self, part, length=20, limit=None):
        """验证时只看训练段。测试时可使用已发生的验证段行为，模型参数保持冻结。"""
        if part not in ("valid", "test"):
            raise ValueError("只为验证集和测试集构造查询")
        past = self.train if part == "valid" else pd.concat([self.train, self.valid])
        future = self.valid if part == "valid" else self.test
        targets = future[future.rating >= 4].drop_duplicates("user")
        if limit:
            targets = targets.sample(min(limit, len(targets)), random_state=42)
        users = torch.tensor(targets.user.to_numpy(copy=True))  # [B]
        target = torch.tensor(targets.movie.to_numpy(copy=True))  # [B]
        seen = interaction_matrix(past, self.n_users, self.n_movies)[users]  # [B, 电影数]
        likes = past[past.rating >= 4].groupby("user").movie
        # 取最近 L 部。验证段追加在训练段之后，组内仍按时间排列。
        offset = likes.cumcount(ascending=False)
        recent = past.loc[offset.index[offset < length]]
        history = torch.full((self.n_users, length), -1)  # [用户数, L]
        row = torch.tensor(recent.user.to_numpy())
        column = -1 - torch.tensor(offset.loc[recent.index].to_numpy())
        history[row, column] = torch.tensor(recent.movie.to_numpy())
        return Queries(users, history[users], seen, target)


def interaction_matrix(rows, n_users, n_movies):
    matrix = torch.zeros(n_users, n_movies, dtype=torch.bool)  # [用户数, 电影数]
    matrix[rows.user.to_numpy(copy=True), rows.movie.to_numpy(copy=True)] = True
    return matrix


def training_likes(data):
    rows = data.train[data.train.rating >= 4]
    return interaction_matrix(rows, data.n_users, data.n_movies).float()  # [用户数, 电影数]
