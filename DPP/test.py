"""第 4 步:在测试集上评估。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import make_kernel, slow_dpp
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
    value = torch.load(MODEL_PATH)["theta"]

    # 1. 整体效果
    orders = {"不重排": ranker_order(test),
              "DPP": rerank(test, value)}
    print(f"theta = {value}")
    for name, order in orders.items():
        ndcg, diversity, adjacent = evaluate(test, order)
        print(f"NDCG@20 {ndcg:.4f}  多样性 {diversity:.4f}  相邻相似度 {adjacent:.4f}  {name}")

    # 2. 检查快速算法:前 20 个用户,结果应该和直接计算行列式一样
    kernel = make_kernel(test["score"][:20], test["genre"][:20], value).double()  # 用高精度,避免误差
    same = sum(slow_dpp(kernel[i], K) == orders["DPP"][i].tolist() for i in range(20))
    print(f"快速算法和直接计算行列式,结果相同的用户:{same} / 20")

    # 3. 看一个用户的列表有什么变化
    show("不重排", test, orders["不重排"], titles)
    show("DPP 重排后", test, orders["DPP"], titles)


if __name__ == "__main__":
    main()
