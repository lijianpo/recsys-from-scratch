"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import FEATURES, TASKS, load_data, make_loader
from model import AITM
from train import MODEL_PATH, evaluate


def main():
    _, _, test, feature_sizes = load_data()

    # 加载训练好的模型
    model = AITM(feature_sizes, num_tasks=len(TASKS))
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果
    for task, auc in zip(TASKS, evaluate(model, make_loader(test))):
        print(f"测试集 {task} AUC: {auc:.4f}")

    # 2. 检查先后顺序:P(love) 大于 P(like) 是不合理的
    with torch.no_grad():
        probs = torch.sigmoid(torch.cat([model(x) for x, _ in make_loader(test)]))
    print(f"P(love) > P(like) 的样本比例: {(probs[:, 1] > probs[:, 0]).float().mean():.4%}")

    # 3. 看几条具体的预测
    print("\n前 5 条测试样本:")
    samples = test[:5]
    x = torch.tensor(samples[FEATURES].values, dtype=torch.long)
    with torch.no_grad():
        probs = torch.sigmoid(model(x))
    for title, rating, prob in zip(samples["title"], samples["rating"], probs):
        print(f"真实评分 {rating} | 预测喜欢 {prob[0]:.2f} | "
              f"预测非常喜欢 {prob[1]:.2f} | {title}")


if __name__ == "__main__":
    main()
