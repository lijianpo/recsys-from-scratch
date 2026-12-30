"""第 4 步:训练模型。运行:python train.py"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_data, to_tensors
from model import DeepFM

EPOCHS = 6
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
MODEL_PATH = "deepfm.pt"


def predict(model, x):
    """预测喜欢的概率 [样本数]。"""
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(batch)) for batch in x.split(BATCH_SIZE)])


def evaluate(model, x, y):
    """计算 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    return roc_auc_score(y, predict(model, x))


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes = load_data()
    train_x, train_y = to_tensors(train)
    valid_x, valid_y = to_tensors(valid)

    model = DeepFM(feature_sizes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(train_y)).split(BATCH_SIZE)  # 打乱样本序号,再分批
        for index in batches:
            loss = loss_fn(model(train_x[index]), train_y[index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        auc = evaluate(model, valid_x, valid_y)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 AUC {best_auc:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
