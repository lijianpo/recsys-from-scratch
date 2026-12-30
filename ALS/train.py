"""第 3 步:交替求解用户向量和电影向量。运行:python train.py"""
import torch

from data import load_data
from model import likes_matrix, solve

EPOCHS = 10
DIM = 64      # 向量长度
ALPHA = 10    # "喜欢过" 比 "没有记录" 多出来的权重
REG = 100     # 正则强度,避免过拟合
MODEL_PATH = "als.pt"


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
    torch.manual_seed(42)
    user_x, movie_x, train, valid, _, _ = load_data()
    likes = likes_matrix(train, len(user_x), len(movie_x))  # [用户数, 电影数]

    movie_vec = torch.randn(len(movie_x), DIM) * 0.01       # 从很小的随机数开始
    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        user_vec = solve(movie_vec, likes, ALPHA, REG)      # 固定电影,求用户 [用户数, D]
        movie_vec = solve(user_vec, likes.T, ALPHA, REG)    # 固定用户,求电影 [电影数, D]

        user_vec = solve(movie_vec, likes, ALPHA, REG)
        recall = recall_at_k(user_vec @ movie_vec.T, train, valid, k=50)
        print(f"第 {epoch} 轮  验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(movie_vec, MODEL_PATH)  # 只需保存电影向量,用户向量随时可以算出来

    print(f"训练完成,最好的结果(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
