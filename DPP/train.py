"""第 3 步:挑选参数。运行:python train.py

DPP 没有训练过程,只要在验证集上选一个合适的 theta。
多样性和准确率不能兼得,所以要先定规则:NDCG@20 最多下降 1%,在此前提下选最多样的。
"""
import torch

from data import load_data
from model import dpp, make_kernel

K = 20            # 从 50 部候选中选 20 部
MAX_DROP = 0.01   # NDCG 最多下降 1%
THETAS = [12, 8, 5, 3, 2, 1]
MODEL_PATH = "dpp.pt"


def evaluate(data, order):
    """order:选出的电影在候选中的位置 [用户数, 20]。返回三个指标。

    NDCG@20:    准确率。喜欢的电影越多、越靠前,分数越高
    多样性:      列表中任意两部电影的平均差异(1 - 相似度),越大越好
    相邻相似度:  相邻两部电影的平均相似度,越小越好
    """
    # 1. NDCG:第 1 名得 1 分,第 2 名约 0.63 分 ……,再除以最理想的排法的得分
    discount = 1 / torch.log2(torch.arange(K) + 2.0)
    like = data["like"].gather(1, order)                                    # [用户数, 20]
    ideal = data["like"].sort(dim=1, descending=True).values[:, :K]
    ndcg = ((like * discount).sum(dim=1) / (ideal * discount).sum(dim=1)).mean().item()

    # 2. 两两相似度,去掉对角线(自己和自己)
    users = torch.arange(len(order)).unsqueeze(1)
    genre = data["genre"][users, order]                                     # [用户数, 20, 18]
    similarity = genre @ genre.transpose(1, 2)                              # [用户数, 20, 20]
    pair_sum = similarity.sum(dim=(1, 2)) - similarity.diagonal(dim1=1, dim2=2).sum(dim=1)
    diversity = 1 - (pair_sum / (K * (K - 1))).mean().item()

    # 3. 相邻相似度:第 i 部和第 i+1 部
    adjacent = similarity.diagonal(offset=1, dim1=1, dim2=2).mean().item()
    return ndcg, diversity, adjacent


def ranker_order(data):
    """对照:不重排,直接取精排的前 20 部。候选已经按精排分数排好了。"""
    return torch.arange(K).expand(len(data["score"]), K)


def rerank(data, theta):
    return dpp(make_kernel(data["score"], data["genre"], theta), K)


def main():
    valid, _, _ = load_data()
    base_ndcg, diversity, adjacent = evaluate(valid, ranker_order(valid))
    print(f"不重排         验证 NDCG@20 {base_ndcg:.4f}  多样性 {diversity:.4f}  相邻相似度 {adjacent:.4f}")

    best, best_diversity = None, 0
    for value in THETAS:
        ndcg, diversity, adjacent = evaluate(valid, rerank(valid, value))
        print(f"theta = {value:<5} 验证 NDCG@20 {ndcg:.4f}  多样性 {diversity:.4f}  相邻相似度 {adjacent:.4f}")
        if ndcg >= base_ndcg * (1 - MAX_DROP) and diversity > best_diversity:
            best, best_diversity = value, diversity

    torch.save({"theta": best}, MODEL_PATH)
    print(f"完成,选中 theta = {best},已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
