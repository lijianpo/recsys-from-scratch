"""第 4 步:在测试集上评估。运行:python test.py(先运行 train.py)

关键指标是 "模拟上线":把重排后的列表展示给模拟用户,看前 10 部平均有多少点击。
"""
import torch

from data import LIST_SIZE, TOP_K, load_data, online_clicks
from model import Evaluator, choose_best, mmr_order, noise_order
from train import MODEL_PATH


def main():
    torch.manual_seed(42)
    _, _, test, titles = load_data()
    evaluator = Evaluator(test["x"].shape[2])
    evaluator.load_state_dict(torch.load(MODEL_PATH))

    # 1. 生成多种排法
    original = torch.arange(LIST_SIZE).expand(len(test["x"]), LIST_SIZE)  # 精排的顺序
    noise = [noise_order(test["score"], noise=0.5) for _ in range(50)]
    mmr = [mmr_order(test["score"], test["genre"], lam) for lam in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]]

    # 2. 比较不同的生成器。"实际" 是模拟用户的点击数,"预测" 是评估器认为的点击数
    print(f"实际 {online_clicks(test, original):.4f}               精排(不重排)")
    for lam, order in zip([0.9, 0.7, 0.5, 0.3], mmr[::2]):
        print(f"实际 {online_clicks(test, order):.4f}               只用 MMR,λ = {lam},不用评估器")
    settings = {"评估器 + 10 种随机排法": noise[:10],
                "评估器 + 50 种随机排法": noise,
                "评估器 + 7 种 MMR 排法": mmr,
                "评估器 + 50 种随机 + 7 种 MMR": noise + mmr}
    for name, orders in settings.items():
        order, predicted = choose_best(evaluator, test["x"], [original] + orders)
        print(f"实际 {online_clicks(test, order):.4f}  预测 {predicted.mean():.4f}  {name}")

    # 3. 看一个列表有什么变化(循环结束后 order 是最后一种设置的结果)
    print("\n第一个测试列表,重排后的前 10 部:")
    for new, old in enumerate(order[0, :TOP_K].tolist(), start=1):
        print(f"  第 {new:>2} 位(精排第 {old + 1:>2} 位)  {titles[test['movie'][0, old]]}")


if __name__ == "__main__":
    main()
