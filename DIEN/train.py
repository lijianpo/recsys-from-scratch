"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_data
from model import DIEN

EPOCHS = 5
BATCH_SIZE = 2048
LEARNING_RATE = 0.003
AUX_WEIGHT = 0.5  # 辅助损失的权重
MODEL_PATH = "dien.pt"


def evaluate(model, dataset):
    """计算 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    user_x, movie, history, y = dataset
    model.eval()
    scores = []
    with torch.no_grad():
        for index in torch.arange(len(y)).split(BATCH_SIZE):
            score, _ = model(user_x[index], movie[index], history[index])
            scores.append(score)
    return roc_auc_score(y, torch.cat(scores))


def main():
    torch.manual_seed(42)

    train, valid, _, user_sizes, movie_genre, _ = load_data()
    user_x, movie, history, y = train

    model = DIEN(user_sizes, movie_genre)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(y)).split(BATCH_SIZE)  # 打乱样本序号,再分批
        for index in batches:
            pred, aux_loss = model(user_x[index], movie[index], history[index])
            # 总损失 = 主任务的损失 + 辅助损失(让 GRU 学会预测用户的下一个行为)
            loss = loss_fn(pred, y[index]) + AUX_WEIGHT * aux_loss
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        auc = evaluate(model, valid)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 AUC {best_auc:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
