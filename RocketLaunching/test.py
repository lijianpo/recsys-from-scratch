"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data, to_tensors
from model import RocketLaunching
from train import evaluate


def count_parameters(network):
    return sum(p.numel() for p in network.parameters())


def main():
    _, _, test, feature_sizes = load_data()
    x, y = to_tensors(test)
    model = RocketLaunching(feature_sizes)

    # 1. 整体效果
    model.load_state_dict(torch.load("light_alone.pt"))
    print(f"测试集 轻网络(自己学)AUC: {evaluate(model, x, y):.4f}")
    model.load_state_dict(torch.load("light_with_booster.pt"))
    print(f"测试集 轻网络(和助推网络一起学)AUC: {evaluate(model, x, y):.4f}")
    print(f"测试集 助推网络(线上不用)AUC: {evaluate(model.forward_booster, x, y):.4f}")
    print(f"参数量(不含 Embedding): 轻网络 {count_parameters(model.light)}, "
          f"助推网络 {count_parameters(model.booster)}")

    # 2. 精排示例:取一个用户在测试集里的 10 部电影,按轻网络的分数从高到低排列
    user = test["user_id"].iloc[0]
    movies = test[test["user_id"] == user].head(10).copy()
    with torch.no_grad():
        movies["prob"] = torch.sigmoid(model(to_tensors(movies)[0])).numpy()
    print("\n一个用户的电影精排结果:")
    for _, row in movies.sort_values("prob", ascending=False).iterrows():
        print(f"预测喜欢 {row['prob']:.2f} | 真实评分 {row['rating']} | {row['title']}")


if __name__ == "__main__":
    main()
