"""用相同的单位向量比较精确检索和倒排索引 IVF。"""

import faiss
import numpy as np
import torch


def make_index(vectors, lists=64):
    """vectors 为 [电影数, D]。先把电影聚为 lists 个簇，再将每部电影加入最近的簇。"""
    dim = vectors.shape[1]
    centers = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(centers, dim, lists, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)
    index.add(vectors)
    return index


def search(index, queries, seen, k=50):
    """queries 为 [B, D]。多取一些结果用于过滤。返回 -1 代表聚类范围内有效候选不足。"""
    _, indices = index.search(queries, min(index.ntotal, k + 300))  # [B, k + 300]
    valid = (indices >= 0) & ~seen[np.arange(len(queries))[:, None], indices]  # [B, k + 300]
    # 对每行从左往右编号，留下前 k 个合法电影。
    position = np.cumsum(valid, axis=1) - 1  # [B, k + 300]
    row, col = np.where(valid & (position < k))
    result = np.full((len(queries), k), -1, dtype=np.int64)  # [B, k]
    result[row, position[row, col]] = indices[row, col]
    # 先少取以节省开销。过滤后仍缺少候选时，只给这些用户查遍已探查的簇。
    short = np.where((result < 0).any(axis=1))[0]  # [候选不足的用户数]
    if len(short):
        _, more = index.search(queries[short], index.ntotal)  # [候选不足的用户数, 电影数]
        for user, items in zip(short, more):
            items = items[items >= 0]
            unseen = items[~seen[user, items]][:k]
            result[user, : len(unseen)] = unseen
    return torch.from_numpy(result)
