"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import GLocalK
from train import MODEL_PATH, rmse


def main():
    train, _, test, titles = load_data()

    # 加载训练好的模型,用训练集的评分预测所有空格子
    model = GLocalK(*train.shape)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    with torch.no_grad():
        prediction = model(train)

    # 1. 整体效果,并和最简单的方法对比:每部电影都预测它在训练集里的平均分
    count = (train > 0).sum(dim=1, keepdim=True)
    movie_mean = train.sum(dim=1, keepdim=True) / count.clamp(min=1)
    movie_mean = torch.where(count > 0, movie_mean, train[train > 0].mean())  # 没有评分的电影用全局平均分
    print(f"测试集 RMSE  GLocal-K: {rmse(prediction, test):.4f}  "
          f"电影平均分: {rmse(movie_mean.expand_as(test), test):.4f}")

    # 2. 看几条具体的预测:第一个用户在测试集里的评分
    user = 0
    movies = test[:, user].nonzero().flatten()[:8]
    print(f"\n第 {user} 个用户:")
    for m in movies.tolist():
        print(f"真实评分 {int(test[m, user])} | 预测评分 {prediction[m, user].clamp(1, 5):.2f} | {titles[m]}")


if __name__ == "__main__":
    main()
