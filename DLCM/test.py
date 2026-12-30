"""第 4 步:在测试集上评估。运行:python test.py(先运行 train.py)

关键指标是 "模拟上线":把重排后的列表展示给模拟用户,看前 10 部平均有多少点击。
"""
import torch

from data import TOP_K, load_data, online_clicks
from train import MODELS, ndcg, predict


def main():
    _, _, test, titles = load_data()

    # 1. 整体效果。精排的分数本来就是从高到低排列的
    scores = {"精排(不重排)": test["score"]}
    for name, model_class in MODELS.items():
        model = model_class(test["x"].shape[2])
        model.load_state_dict(torch.load(f"{name}.pt"))
        scores[name] = predict(model, test["x"])
    for name, score in scores.items():
        order = score.argsort(dim=1, descending=True)   # 按分数重新排序 [列表数, 20]
        print(f"日志 NDCG@10 {ndcg(score, test['click']):.4f}  "
              f"模拟上线点击数 {online_clicks(test, order):.4f}  {name}")

    # 2. 看一个列表有什么变化(循环结束后 order 就是 DLCM 的顺序)
    print("\n第一个测试列表,DLCM 重排后的前 10 部:")
    for new, old in enumerate(order[0, :TOP_K].tolist(), start=1):
        print(f"  第 {new:>2} 位(精排第 {old + 1:>2} 位)  {titles[test['movie'][0, old]]}")


if __name__ == "__main__":
    main()
