"""第 5 步:比较校准前后的效果。运行:python test.py(先运行 train.py)

在验证集上学习校准函数,在测试集上检查效果。
"""
import torch
from sklearn.metrics import log_loss, roc_auc_score

from calibrate import ece, isotonic_regression, pcoc, platt_scaling, sampling_correction
from data import load_data, to_tensors
from model import DeepFM
from train import MODEL_PATH, predict


def main():
    _, valid, test, feature_sizes = load_data()
    valid_x, valid_y = to_tensors(valid)
    test_x, test_y = to_tensors(test)

    # 加载训练好的模型,得到未校准的概率。sklearn 使用 numpy 数组和 64 位小数
    model = DeepFM(feature_sizes)
    model.load_state_dict(torch.load(MODEL_PATH))
    valid_p = predict(model, valid_x).double().numpy()
    test_p = predict(model, test_x).double().numpy()
    valid_y, test_y = valid_y.numpy(), test_y.numpy()

    # 比较四种结果
    results = {
        "未校准": test_p,
        "公式修正": sampling_correction(valid_p, valid_y, test_p),
        "Platt 缩放": platt_scaling(valid_p, valid_y, test_p),
        "保序回归": isotonic_regression(valid_p, valid_y, test_p),
    }
    print("测试集 AUC 越大越好;LogLoss 和 ECE 越小越好;PCOC 越接近 1 越好")
    for name, p in results.items():
        print(f"AUC {roc_auc_score(test_y, p):.4f} | LogLoss {log_loss(test_y, p):.4f} | "
              f"ECE {ece(p, test_y):.4f} | PCOC {pcoc(p, test_y):.4f} | {name}")

    # 看看分段的情况:预测概率 0.7~0.8 的样本,真的有 70%~80% 是正样本吗?
    print("\n预测区间     未校准的真实比例   Platt 缩放后的真实比例")
    for i in range(10):
        low, high = i / 10, (i + 1) / 10
        rates = []
        for p in (test_p, results["Platt 缩放"]):
            inside = (p >= low) & (p < high)
            rates.append(f"{test_y[inside].mean():.2f}" if inside.any() else "无样本")
        print(f"{low:.1f} ~ {high:.1f}        {rates[0]:>6}             {rates[1]:>6}")


if __name__ == "__main__":
    main()
