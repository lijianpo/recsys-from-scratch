"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data, to_tensors
from model import NN
from train import MODEL_PATH, evaluate


def main():
    _, _, test, feature_sizes, genre_names = load_data()

    # 加载训练好的模型
    model = NN(feature_sizes, len(genre_names))
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果。两种 AUC 的区别只在于测试集是否包含评分为 3 的样本
    clear = test[test["rating"] != 3]
    print(f"测试集 AUC(去掉 3 分样本): {evaluate(model, *to_tensors(clear, genre_names)):.4f}")
    print(f"测试集 AUC(包含 3 分样本): {evaluate(model, *to_tensors(test, genre_names)):.4f}")

    # 2. 精排示例:取一个用户在测试集里的 10 部电影,按预测分数从高到低排列
    user = test["user_id"].iloc[0]
    movies = test[test["user_id"] == user].head(10).copy()
    x, genres, _ = to_tensors(movies, genre_names)
    with torch.no_grad():
        movies["prob"] = torch.sigmoid(model(x, genres)).numpy()

    print("\n一个用户的电影精排结果:")
    for _, row in movies.sort_values("prob", ascending=False).iterrows():
        print(f"预测喜欢 {row['prob']:.2f} | 真实评分 {row['rating']} | {row['title']}")


if __name__ == "__main__":
    main()
