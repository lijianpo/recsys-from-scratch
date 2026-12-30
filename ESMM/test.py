"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import FEATURES, load_data, make_loader
from model import ESMM
from train import MODEL_PATH, evaluate


def main():
    _, _, test, feature_sizes = load_data()

    # 加载训练好的模型
    model = ESMM(feature_sizes)
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果
    ctr_auc, ctcvr_auc, cvr_auc = evaluate(model, make_loader(test))
    print(f"测试集 CTR   AUC(点击,全部样本): {ctr_auc:.4f}")
    print(f"测试集 CTCVR AUC(点击且购买,全部样本): {ctcvr_auc:.4f}")
    print(f"测试集 CVR   AUC(购买,仅点击过的样本): {cvr_auc:.4f}")

    # 2. 看几条具体的预测
    print("\n前 5 条测试样本:")
    samples = test[:5]
    x = torch.tensor(samples[FEATURES].values, dtype=torch.long)
    with torch.no_grad():
        probs = torch.stack(model(x), dim=1)
    for title, rating, (ctr, cvr, ctcvr) in zip(samples["title"], samples["rating"], probs):
        print(f"真实评分 {rating} | 点击 {ctr:.2f} x 点击后购买 {cvr:.2f} "
              f"= 点击且购买 {ctcvr:.2f} | {title}")


if __name__ == "__main__":
    main()
