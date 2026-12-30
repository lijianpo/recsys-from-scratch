"""第 3 步:训练模型。运行:python train.py

先训练 FM,再用 FM 的参数初始化 FNN,接着训练 FNN。
"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_data, to_tensors
from model import FM, FNN

FM_EPOCHS = 3   # 第一阶段:训练 FM
FNN_EPOCHS = 6  # 第二阶段:训练 FNN
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
FM_PATH = "fm.pt"
MODEL_PATH = "fnn.pt"


def evaluate(model, x, y):
    """计算 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    model.eval()
    with torch.no_grad():
        scores = torch.cat([model(batch) for batch in x.split(BATCH_SIZE)])
    return roc_auc_score(y, scores)


def train_model(name, model, epochs, path, train_x, train_y, valid_x, valid_y):
    """训练一个模型,并把验证集上最好的参数保存到 path。两个阶段都用这个函数。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, epochs + 1):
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
        print(f"{name} 第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), path)

    print(f"{name} 训练完成,最好的模型(验证 AUC {best_auc:.4f})已保存到 {path}")


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes = load_data()
    data = (*to_tensors(train), *to_tensors(valid))

    # 第一阶段:训练 FM
    fm = FM(feature_sizes)
    train_model("FM", fm, FM_EPOCHS, FM_PATH, *data)
    fm.load_state_dict(torch.load(FM_PATH))

    # 第二阶段:用 FM 的参数初始化 FNN,再训练
    fnn = FNN(feature_sizes)
    fnn.load_from_fm(fm)
    train_model("FNN", fnn, FNN_EPOCHS, MODEL_PATH, *data)


if __name__ == "__main__":
    main()
