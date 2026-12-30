"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_data, make_loader
from model import ESMM

EPOCHS = 5
LEARNING_RATE = 0.001
MODEL_PATH = "esmm.pt"


def evaluate(model, loader):
    """计算三个 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(torch.stack(model(x), dim=1))  # [B, 3],三列是 ctr, cvr, ctcvr
            labels.append(y)
    preds, labels = torch.cat(preds), torch.cat(labels)
    like, love = labels[:, 0], labels[:, 1]
    clicked = like == 1
    ctr_auc = roc_auc_score(like, preds[:, 0])
    ctcvr_auc = roc_auc_score(love, preds[:, 2])
    cvr_auc = roc_auc_score(love[clicked], preds[clicked, 1])  # CVR 只能在点击过的样本上评估
    return ctr_auc, ctcvr_auc, cvr_auc


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes = load_data()
    train_loader = make_loader(train, shuffle=True)
    valid_loader = make_loader(valid)

    model = ESMM(feature_sizes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCELoss()  # 二分类损失。模型已经输出概率,所以不用自带 sigmoid 的版本

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            ctr, _, ctcvr = model(x)
            # 两个损失都用全部样本计算。cvr 没有自己的损失,通过 ctcvr 间接学习
            loss = loss_fn(ctr, y[:, 0]) + loss_fn(ctcvr, y[:, 1])

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        aucs = evaluate(model, valid_loader)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(train_loader):.4f}  "
              f"验证 AUC: CTR {aucs[0]:.4f}, CTCVR {aucs[1]:.4f}, CVR {aucs[2]:.4f}", flush=True)
        if aucs[0] + aucs[1] > best_auc:
            best_auc = aucs[0] + aucs[1]
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
