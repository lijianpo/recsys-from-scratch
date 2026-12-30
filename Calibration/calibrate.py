"""第 3 步:概率校准的三种方法和三个指标。

为什么要校准:AUC 只看排序对不对,不管概率准不准。把所有概率都除以 10,AUC 一点不变。
但有些场景需要准确的概率,例如广告按 "点击率 x 出价" 排序和扣费,点击率高估一倍就会多扣一倍的钱。

校准方法的共同点:在验证集上学一个 "旧概率 -> 新概率" 的函数。
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from data import NEGATIVE_KEEP_RATE


def logit(p):
    """概率 -> 分数,是 sigmoid 的反函数。"""
    p = np.clip(p, 1e-6, 1 - 1e-6)  # 避免出现 log(0)
    return np.log(p / (1 - p))


# ---------- 三种校准方法。输入:验证集的概率和标签、测试集的概率;输出:校准后的测试集概率 ----------

def sampling_correction(valid_p, valid_y, test_p):
    """公式修正:负样本只留了 w,就按比例还原回去。不需要验证集。"""
    return test_p / (test_p + (1 - test_p) / NEGATIVE_KEEP_RATE)


def platt_scaling(valid_p, valid_y, test_p):
    """Platt 缩放:新概率 = sigmoid(a * 旧分数 + b),只学 a 和 b 两个数。"""
    model = LogisticRegression().fit(logit(valid_p).reshape(-1, 1), valid_y)
    return model.predict_proba(logit(test_p).reshape(-1, 1))[:, 1]


def isotonic_regression(valid_p, valid_y, test_p):
    """保序回归:学一条只升不降的阶梯线。比 Platt 灵活,但需要的数据更多。"""
    model = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
    return model.fit(valid_p, valid_y).predict(test_p)


# ---------- 指标 ----------

def pcoc(p, y):
    """预测的平均概率 / 真实的正样本比例。1 最好,大于 1 表示高估。"""
    return p.mean() / y.mean()


def ece(p, y, num_bins=10):
    """期望校准误差:按概率分成 10 段,看每段的平均预测和真实比例差多少。0 最好。"""
    bins = np.minimum((p * num_bins).astype(int), num_bins - 1)
    error = 0
    for i in range(num_bins):
        inside = bins == i
        if inside.any():
            error += inside.mean() * abs(p[inside].mean() - y[inside].mean())
    return error
