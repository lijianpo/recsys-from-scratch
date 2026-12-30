"""第 3 步:训练三个模型。运行:python train.py

训练标签是点击 click(有位置偏差)。挑选模型时也只看点击,因为真实系统中看不到 "真实喜好"。
"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from data import load_data, to_tensors
from model import PAL, Naive, ShallowTower

EPOCHS = 6
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
# 位置参数只有 10 个数,需要移动的距离又很大(例如从 2 降到 -1.6),用 0.001 训练 6 轮走不到,所以调大
POSITION_LEARNING_RATE = 0.03
MODELS = {"naive": Naive, "shallow_tower": ShallowTower, "pal": PAL}


def predict_click(model, x, position):
    """预测点击概率 [样本数]。"""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x_batch, position_batch) for x_batch, position_batch
                          in zip(x.split(BATCH_SIZE), position.split(BATCH_SIZE))])


def train_model(name, model, train, valid):
    x, position, click, _ = train
    valid_x, valid_position, valid_click, _ = valid
    # 主模型和位置参数使用不同的学习率。Naive 没有位置参数,第二组是空的
    position_params = [p for key, p in model.named_parameters() if not key.startswith("main.")]
    optimizer = torch.optim.Adam([{"params": model.main.parameters()},
                                  {"params": position_params, "lr": POSITION_LEARNING_RATE}],
                                 lr=LEARNING_RATE)
    loss_fn = nn.BCELoss()  # 模型输出的已经是概率

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(click)).split(BATCH_SIZE)  # 打乱样本序号,再分批
        for index in batches:
            loss = loss_fn(model(x[index], position[index]), click[index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集上预测点击的效果,只保存最好的模型
        auc = roc_auc_score(valid_click, predict_click(model, valid_x, valid_position))
        print(f"{name} 第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 点击 AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), f"{name}.pt")


def main():
    train, valid, _, feature_sizes = load_data()
    train, valid = to_tensors(train), to_tensors(valid)
    for name, model_class in MODELS.items():
        torch.manual_seed(42)  # 三个模型用同样的随机种子
        train_model(name, model_class(feature_sizes), train, valid)
    print("训练完成")


if __name__ == "__main__":
    main()
