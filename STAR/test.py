"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import DOMAINS, load_data, to_tensors
from model import STAR
from train import MODEL_PATH, evaluate


def main():
    _, _, test, feature_sizes = load_data()

    # 加载训练好的模型
    model = STAR(feature_sizes)
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果
    print(f"测试集 AUC: {evaluate(model, *to_tensors(test)):.4f}")
    for i, name in enumerate(DOMAINS):
        part = test[test["domain"] == i]
        print(f"  {name} AUC: {evaluate(model, *to_tensors(part)):.4f}({len(part)} 条)")

    # 2. 精排示例:取一个用户在测试集里的 10 部电影,按预测分数从高到低排列
    user = test["user_id"].iloc[0]
    movies = test[test["user_id"] == user].head(10).copy()
    x, _ = to_tensors(movies)
    with torch.no_grad():
        movies["prob"] = torch.sigmoid(model(x)).numpy()

    print("\n一个用户的电影精排结果:")
    for _, row in movies.sort_values("prob", ascending=False).iterrows():
        print(f"预测喜欢 {row['prob']:.2f} | 真实评分 {row['rating']} | {row['title']}")


if __name__ == "__main__":
    main()
