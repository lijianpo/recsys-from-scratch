"""第 3 步:计算电影相似度。运行:python train.py

协同过滤没有训练过程,只要统计一遍。这里用验证集选出 "看用户最近几部电影" 最合适。
"""
import torch

from data import load_data
from model import movie_similarity, likes_matrix, recent_matrix

MODEL_PATH = "itemcf.pt"


def recall_at_k(scores, seen, target, k):
    """Recall@K:有多少比例的用户,他的目标电影出现在召回的前 K 部里。

    seen 是用户已经喜欢过的电影,不再重复召回。
    """
    scores = scores.clone()
    scores[seen[:, 0], seen[:, 1]] = -float("inf")
    users, movies = target[:, 0], target[:, 1]
    top_k = scores[users].topk(k, dim=1).indices        # [用户数, K]
    hit = (top_k == movies.unsqueeze(1)).any(dim=1)     # 目标电影是否在前 K 部里
    return hit.float().mean().item()


def main():
    user_x, movie_x, train, valid, _, _ = load_data()
    likes = likes_matrix(train, len(user_x), len(movie_x))  # [用户数, 电影数]
    similarity = movie_similarity(likes)                     # [电影数, 电影数]

    best_recall = 0
    for recent in [1, 3, 10, 30, 10000]:  # 10000 相当于使用全部历史
        # 电影的分数 = 它和用户最近喜欢的几部电影的相似度之和
        history = recent_matrix(train, len(user_x), len(movie_x), recent)
        recall = recall_at_k(history @ similarity, train, valid, k=50)
        print(f"使用最近 {recent:<5} 部  验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save({"similarity": similarity, "recent": recent}, MODEL_PATH)

    print(f"完成,最好的结果(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
