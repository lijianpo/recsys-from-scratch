"""教师先训练并冻结，学生同时学习真实标签和教师的软标签。"""

import torch
from torch.nn import functional as F

from stages.CoarseRanking.model import SmallMLP


def student_loss(student, teacher, label, weight, temperature=2):
    hard = F.binary_cross_entropy_with_logits(student, label)  # 三个输入都是 [B]，损失是标量
    soft_label = (teacher / temperature).sigmoid()  # [B]
    soft = F.binary_cross_entropy_with_logits(student / temperature, soft_label)
    return (1 - weight) * hard + weight * temperature**2 * soft


def train_student(sizes, train, teacher_scores, weight):
    # 让有蒸馏和无蒸馏的两个学生从相同权重开始，使用相同的训练顺序。
    torch.manual_seed(42)
    model = SmallMLP(sizes)
    x, y = train  # [N, 6]，[N]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.006)
    for _ in range(4):
        for ids in torch.randperm(len(y)).split(2048):
            loss = student_loss(model(x[ids]), teacher_scores[ids], y[ids], weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.state_dict()
