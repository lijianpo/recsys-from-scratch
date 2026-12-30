"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import DOMAINS, FEATURES, TASKS, load_data, make_loader
from model import PEPNet
from train import MODEL_PATH, evaluate


def main():
    _, _, test, feature_sizes = load_data()

    # 加载训练好的模型
    model = PEPNet(feature_sizes, num_tasks=len(TASKS))
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果
    for task, auc in zip(TASKS, evaluate(model, make_loader(test))):
        print(f"测试集 {task} AUC: {auc:.4f}")
    for i, name in enumerate(DOMAINS):
        like_auc, love_auc = evaluate(model, make_loader(test[test["domain"] == i]))
        print(f"  {name} like AUC: {like_auc:.4f}, love AUC: {love_auc:.4f}")

    # 2. 看几条具体的预测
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
