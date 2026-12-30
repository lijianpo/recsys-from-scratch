"""第 3 步:训练模型。运行:python train.py

训练两次作对比:轻网络自己学,以及轻网络和助推网络一起学。
"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_data, to_tensors
from model import RocketLaunching

EPOCHS = 6
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
HINT_WEIGHT = 0.1  # 提示损失的权重


def evaluate(predict, x, y):
    """计算 AUC。predict 是打分函数,AUC 越接近 1 越好。"""
    with torch.no_grad():
        scores = torch.cat([predict(batch) for batch in x.split(BATCH_SIZE)])
    return roc_auc_score(y, scores)


def train_model(name, feature_sizes, train_x, train_y, valid_x, valid_y, use_booster):
    torch.manual_seed(42)  # 两次训练用同样的随机种子
    model = RocketLaunching(feature_sizes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        for index in torch.randperm(len(train_y)).split(BATCH_SIZE):  # 打乱样本序号,再分批
            x, y = train_x[index], train_y[index]
            if use_booster:
                light, booster = model.forward_both(x)
                # 提示损失:轻网络的分数要接近助推网络。
                # detach 表示只让轻网络靠近助推网络,不让助推网络被轻网络拖累
                hint_loss = ((light - booster.detach()) ** 2).mean()
                loss = loss_fn(light, y) + loss_fn(booster, y) + HINT_WEIGHT * hint_loss
            else:
                loss = loss_fn(model(x), y)
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数

        # 每轮结束后看验证集效果,只保存轻网络最好的模型
        auc = evaluate(model, valid_x, valid_y)
        message = f"{name} 第 {epoch} 轮  验证 AUC: 轻网络 {auc:.4f}"
        if use_booster:
            message += f", 助推网络 {evaluate(model.forward_booster, valid_x, valid_y):.4f}"
        print(message, flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), f"{name}.pt")


def main():
    train, valid, _, feature_sizes = load_data()
    data = (*to_tensors(train), *to_tensors(valid))
    train_model("light_alone", feature_sizes, *data, use_booster=False)
    train_model("light_with_booster", feature_sizes, *data, use_booster=True)
    print("训练完成")


if __name__ == "__main__":
    main()
