"""第 3 步:训练评估器。运行:python train.py

生成器只用到精排分数和电影类型,没有需要训练的参数,所以只训练评估器。
"""
import torch
import torch.nn as nn

from data import load_data
from model import Evaluator

EPOCHS = 8
BATCH_SIZE = 128
LEARNING_RATE = 0.001
MODEL_PATH = "evaluator.pt"


def evaluate(model, data):
    """验证损失:预测的点击概率和真实点击差多少,越小越好。"""
    model.eval()
    with torch.no_grad():
        return nn.functional.binary_cross_entropy_with_logits(model(data["x"]), data["click"]).item()


def main():
    torch.manual_seed(42)
    train, valid, _, _ = load_data()
    model = Evaluator(train["x"].shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 每个位置都是一道 "点不点击" 的二分类题

    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(train["x"])).split(BATCH_SIZE)  # 打乱列表,再分批
        for index in batches:
            loss = loss_fn(model(train["x"][index]), train["click"][index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        valid_loss = evaluate(model, valid)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  验证损失 {valid_loss:.4f}", flush=True)
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的评估器(验证损失 {best_loss:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
