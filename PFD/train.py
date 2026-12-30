"""第 3 步:训练模型。运行:python train.py

训练两个学生作对比:一个自己学,一个跟老师学。它们的结构和随机种子完全相同。
"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import PRIVILEGED, load_data, to_tensors
from model import Student, Teacher

EPOCHS = 6
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
DISTILL_WEIGHT = 0.5  # 蒸馏损失占的比例


def evaluate(model, inputs, y):
    """计算 AUC。inputs 是模型的输入,学生是 (x,),老师是 (x, 优势特征)。"""
    model.eval()
    with torch.no_grad():
        scores = torch.cat([model(*batch) for batch in zip(*[t.split(BATCH_SIZE) for t in inputs])])
    return roc_auc_score(y, scores)


def train_student(name, feature_sizes, train, valid, use_teacher):
    torch.manual_seed(42)
    x, p, y = train
    valid_x, valid_p, valid_y = valid
    loss_fn = nn.BCEWithLogitsLoss()  # 标签可以是 0/1,也可以是 0~1 之间的概率

    student = Student(feature_sizes)
    student_optimizer = torch.optim.Adam(student.parameters(), lr=LEARNING_RATE)
    if use_teacher:
        teacher = Teacher(feature_sizes, len(PRIVILEGED))
        teacher_optimizer = torch.optim.Adam(teacher.parameters(), lr=LEARNING_RATE)

    best_auc = best_teacher_auc = 0
    for epoch in range(1, EPOCHS + 1):
        student.train()
        generator = torch.Generator().manual_seed(epoch)  # 保证两个学生看到的样本顺序相同
        for index in torch.randperm(len(y), generator=generator).split(BATCH_SIZE):
            pred = student(x[index])
            loss = loss_fn(pred, y[index])

            if use_teacher:
                # 1. 老师用真实标签学习,不受学生影响
                teacher.train()
                teacher_pred = teacher(x[index], p[index])
                teacher_loss = loss_fn(teacher_pred, y[index])
                teacher_optimizer.zero_grad()
                teacher_loss.backward()
                teacher_optimizer.step()

                # 2. 学生同时向真实标签和老师学习。第 1 轮老师还没学好,先不模仿
                if epoch > 1:
                    soft_label = torch.sigmoid(teacher_pred.detach())  # 老师给出的概率 [B]
                    distill_loss = loss_fn(pred, soft_label)
                    loss = (1 - DISTILL_WEIGHT) * loss + DISTILL_WEIGHT * distill_loss

            student_optimizer.zero_grad()  # 清空旧梯度
            loss.backward()                # 反向传播,计算梯度
            student_optimizer.step()       # 更新参数

        # 每轮结束后看验证集效果,只保存最好的模型
        auc = evaluate(student, (valid_x,), valid_y)
        message = f"{name} 第 {epoch} 轮  验证 AUC: 学生 {auc:.4f}"
        if auc > best_auc:
            best_auc = auc
            torch.save(student.state_dict(), f"{name}.pt")
        if use_teacher:
            teacher_auc = evaluate(teacher, (valid_x, valid_p), valid_y)
            message += f", 老师 {teacher_auc:.4f}"
            if teacher_auc > best_teacher_auc:
                best_teacher_auc = teacher_auc
                torch.save(teacher.state_dict(), "teacher.pt")
        print(message, flush=True)


def main():
    train, valid, _, feature_sizes = load_data()
    train, valid = to_tensors(train), to_tensors(valid)
    train_student("student_alone", feature_sizes, train, valid, use_teacher=False)
    train_student("student_distilled", feature_sizes, train, valid, use_teacher=True)
    print("训练完成")


if __name__ == "__main__":
    main()
