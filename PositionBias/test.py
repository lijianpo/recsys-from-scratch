"""第 4 步:在测试集上评估。运行:python test.py(先运行 train.py)

关键:用真实喜好 like 来评估,看哪个模型没有被位置偏差带偏。
"""
import torch
from sklearn.metrics import roc_auc_score

from data import SEEN_PROB, load_data, to_tensors
from train import BATCH_SIZE, MODELS


def main():
    _, _, test, feature_sizes = load_data()
    x, _, _, like = to_tensors(test)

    # 1. 用真实喜好评估
    for name, model_class in MODELS.items():
        model = model_class(feature_sizes)
        model.load_state_dict(torch.load(f"{name}.pt"))
        model.eval()
        with torch.no_grad():
            score = torch.cat([model.score(batch) for batch in x.split(BATCH_SIZE)])
        print(f"测试集 {name} 真实喜好 AUC: {roc_auc_score(like, score):.4f}")

    # 2. PAL 学到的 "看到概率" 和模拟时用的标准答案对比(循环结束后 model 就是 PAL)
    #    只有相对大小有意义,所以都除以第 1 位的值
    with torch.no_grad():
        learned = model.seen_prob(torch.arange(10))
    print("\n位置   标准答案   PAL 学到的")
    for i in range(10):
        print(f"{i + 1:>3}      {SEEN_PROB[i]:.2f}       {learned[i] / learned[0]:.2f}")


if __name__ == "__main__":
    main()
