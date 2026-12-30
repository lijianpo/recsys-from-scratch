"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import DIEN
from train import MODEL_PATH, evaluate


def main():
    _, _, test, user_sizes, movie_genre, titles = load_data()

    # 加载训练好的模型
    model = DIEN(user_sizes, movie_genre)
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果
    print(f"测试集 AUC: {evaluate(model, test):.4f}")

    # 2. 精排示例:第一个用户在测试集里的电影,按预测分数从高到低排列
    user_x, movie, history, y = [t[test[0][:, 0] == 0] for t in test]
    with torch.no_grad():
        score, _ = model(user_x, movie, history)
        probs = torch.sigmoid(score)

    print("\n一个用户的电影精排结果:")
    for i in probs.argsort(descending=True).tolist():
        print(f"预测喜欢 {probs[i]:.2f} | 是否真的喜欢 {int(y[i])} | {titles[movie[i]]}")


if __name__ == "__main__":
    main()
