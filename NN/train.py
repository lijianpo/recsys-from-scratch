"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_data, to_tensors
from model import NN

EPOCHS = 10
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5  # 让 Embedding 的数值不要太大,防止过拟合
MODEL_PATH = "nn.pt"


def evaluate(model, x, genres, y):
    """计算 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    model.eval()  # 评估时关闭 Dropout
    with torch.no_grad():
        scores = torch.cat([model(a, b) for a, b in
                            zip(x.split(BATCH_SIZE), genres.split(BATCH_SIZE))])
    return roc_auc_score(y, scores)


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes, genre_names = load_data()
    x, genres, y = to_tensors(train, genre_names)
    valid_data = to_tensors(valid, genre_names)

    model = NN(feature_sizes, len(genre_names))
    optimizer = torch.optim.Adam([
        {"params": model.embeddings.parameters(), "weight_decay": WEIGHT_DECAY},
        {"params": model.genre_layer.parameters()},
        {"params": model.mlp.parameters()},
    ], lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()  # 训练时打开 Dropout
        total_loss = 0
        batches = torch.randperm(len(y)).split(BATCH_SIZE)  # 打乱样本序号,再分批
        for index in batches:
            loss = loss_fn(model(x[index], genres[index]), y[index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        auc = evaluate(model, *valid_data)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 AUC {best_auc:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
