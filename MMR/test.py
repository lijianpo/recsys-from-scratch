"""第 4 步:在测试集上评估。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import rule
from train import K, MODEL_PATH, evaluate, ranker_order, rerank


def show(name, data, order, titles):
    """打印第一个用户的前 10 部。"""
    print(f"\n{name}:")
    genre_count = (data["genre"][0, order[0, :10]].sum(dim=0) > 0).sum().item()
    for i in order[0, :10].tolist():
        print(f"  {'喜欢  ' if data['like'][0, i] else '不喜欢'}  {titles[data['movie'][0, i]]}")
    print(f"  前 10 部一共覆盖 {genre_count} 个类型")


def main():
    _, test, titles = load_data()
    value = torch.load(MODEL_PATH)["lam"]

    # 1. 整体效果
    orders = {"不重排": ranker_order(test),
              "规则打散": rule(test["score"], test["genre"], K),
              "MMR": rerank(test, value)}
    print(f"λ = {value}")
    for name, order in orders.items():
        ndcg, diversity, adjacent = evaluate(test, order)
        print(f"NDCG@20 {ndcg:.4f}  多样性 {diversity:.4f}  相邻相似度 {adjacent:.4f}  {name}")

    # 2. 看一个用户的列表有什么变化
    show("不重排", test, orders["不重排"], titles)
    show("MMR 重排后", test, orders["MMR"], titles)


if __name__ == "__main__":
    main()
