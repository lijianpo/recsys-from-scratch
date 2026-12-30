"""第 3 步:训练模型。运行:python train.py

先训练树模型,再把叶子编号作为特征训练 LR。
"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import TREE_FEATURES, load_data, to_tensors
from model import LR, NUM_LEAVES, NUM_TREES, leaf_index, train_gbdt

EPOCHS = 6
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
GBDT_PATH = "gbdt.txt"
MODEL_PATH = "gbdt_lr.pt"


def evaluate(model, x, y):
    """计算 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    model.eval()
    with torch.no_grad():
        scores = torch.cat([model(batch) for batch in x.split(BATCH_SIZE)])
    return roc_auc_score(y, scores)


def make_input(gbdt, df):
    """LR 的输入 = 6 个原始类别特征 + 100 个叶子编号。"""
    x, y = to_tensors(df)
    return torch.cat([x, leaf_index(gbdt, df[TREE_FEATURES])], dim=1), y  # [样本数, 106], [样本数]


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes = load_data()

    # 第一阶段:训练树模型
    gbdt = train_gbdt(train[TREE_FEATURES], train["like"])
    gbdt.save_model(GBDT_PATH)
    auc = roc_auc_score(valid["like"], gbdt.predict(valid[TREE_FEATURES]))
    print(f"GBDT 训练完成  验证 AUC {auc:.4f}", flush=True)

    # 第二阶段:训练 LR
    train_x, train_y = make_input(gbdt, train)
    valid_x, valid_y = make_input(gbdt, valid)
    model = LR(feature_sizes + [NUM_LEAVES] * NUM_TREES)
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
