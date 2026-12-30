"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import DEEP_FEATURES, WIDE_FEATURES, load_data, make_loader
from model import WideDeep

EPOCHS = 6
LEARNING_RATE = 0.001
MODEL_PATH = "wide_deep.pt"


def build_model(feature_sizes):
    return WideDeep([feature_sizes[name] for name in WIDE_FEATURES],
                    [feature_sizes[name] for name in DEEP_FEATURES])


def evaluate(model, loader):
    """计算 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for wide_x, deep_x, y in loader:
            scores.append(model(wide_x, deep_x))  # AUC 只看分数的高低顺序,不用转成概率
            labels.append(y)
    return roc_auc_score(torch.cat(labels), torch.cat(scores))


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes = load_data()
    train_loader = make_loader(train, shuffle=True)
    valid_loader = make_loader(valid)

    model = build_model(feature_sizes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for wide_x, deep_x, y in train_loader:
            loss = loss_fn(model(wide_x, deep_x), y)
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,Wide 和 Deep 同时得到梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        auc = evaluate(model, valid_loader)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(train_loader):.4f}  "
              f"验证 AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 AUC {best_auc:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
