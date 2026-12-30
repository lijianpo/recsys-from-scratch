"""将电影类型、年代和片名字符片段拼在一起。编码阶段只读取电影目录。"""

import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch.nn import functional as F

from DeepFM.data import download
from stages.common.data import read_table


def movie_vectors():
    download()
    movies = read_table("movies", ["id", "title", "genres"])
    genre = torch.tensor(movies.genres.str.get_dummies("|").values, dtype=torch.float32)
    year = movies.title.str.extract(r"\((\d{4})\)$", expand=False).fillna("1900").astype(int)
    decade = F.one_hot(torch.tensor((year // 10 - 190).to_numpy())).float()  # [电影数, 年代数]
    # 字符三元组保留少量片名差异。类型的权重最大。拼接后为 [电影数, 特征数]。
    hasher = HashingVectorizer(analyzer="char", ngram_range=(3, 3), n_features=64)
    title = torch.tensor(hasher.transform(movies.title).toarray(), dtype=torch.float32)  # [电影数, 64]
    vectors = torch.cat([F.normalize(genre, dim=1), 0.5 * decade, 0.4 * title], dim=1)
    return vectors, movies.title.tolist()


def split_vectors(vectors):
    # 随机留出 20% 电影，只在 test.py 衡量重建误差。
    ids = torch.randperm(len(vectors), generator=torch.Generator().manual_seed(42))
    cut = int(0.8 * len(ids))
    return vectors[ids[:cut]], vectors[ids[cut:]]  # [训练电影数, 特征数]，[测试电影数, 特征数]
