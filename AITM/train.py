"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import TASKS, load_data, make_loader
from model import AITM

EPOCHS = 5
LEARNING_RATE = 0.001
PENALTY_WEIGHT = 0.6  # 违反先后顺序时的惩罚力度
MODEL_PATH = "aitm.pt"


def evaluate(model, loader):
    """计算每个任务的 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(torch.sigmoid(model(x)))  # sigmoid 把输出变成 0~1 的概率
            labels.append(y)
    preds, labels = torch.cat(preds), torch.cat(labels)
    return [roc_auc_score(labels[:, i], preds[:, i]) for i in range(len(TASKS))]


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes = load_data()
    train_loader = make_loader(train, shuffle=True)
    valid_loader = make_loader(valid)

    model = AITM(feature_sizes, num_tasks=len(TASKS))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            pred = model(x)
            # 总损失 = 任务 1 的损失 + 任务 2 的损失
            loss = loss_fn(pred[:, 0], y[:, 0]) + loss_fn(pred[:, 1], y[:, 1])
            # 行为顺序惩罚:如果预测的 P(love) 大于 P(like),超出多少就罚多少
            prob = torch.sigmoid(pred)
            loss = loss + PENALTY_WEIGHT * torch.relu(prob[:, 1] - prob[:, 0]).mean()

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        aucs = evaluate(model, valid_loader)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(train_loader):.4f}  "
              f"验证 AUC: like {aucs[0]:.4f}, love {aucs[1]:.4f}", flush=True)
        if sum(aucs) > best_auc:
            best_auc = sum(aucs)
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
