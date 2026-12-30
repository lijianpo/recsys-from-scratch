"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import DIN
from train import MODEL_PATH, evaluate


def main():
    _, _, test, user_sizes, movie_genre, titles = load_data()

    # 加载训练好的模型
    model = DIN(user_sizes, movie_genre)
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果
    print(f"测试集 AUC: {evaluate(model, test):.4f}")

    # 2. 精排示例:第一个用户在测试集里的电影,按预测分数从高到低排列
    user_x, movie, history, y = [t[test[0][:, 0] == 0] for t in test]
    with torch.no_grad():
        probs = torch.sigmoid(model(user_x, movie, history))
        # 单独取出注意力权重,看看模型关注了哪些历史电影
        weights = model.attention(model.embed_movie(movie), model.embed_movie(history), history > 0)

    print("\n一个用户的电影精排结果:")
    for i in probs.argsort(descending=True).tolist():
        print(f"预测喜欢 {probs[i]:.2f} | 是否真的喜欢 {int(y[i])} | {titles[movie[i]]}")

    best = probs.argmax()
    print(f"\n给《{titles[movie[best]]}》打分时,最关注的 5 部历史电影(平均权重为 0.05):")
    top = weights[best].topk(5)
    for weight, position in zip(top.values, top.indices):
        print(f"权重 {weight:.2f} | {titles[history[best, position]]}")


if __name__ == "__main__":
    main()
