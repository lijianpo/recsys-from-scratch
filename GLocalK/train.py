"""第 3 步:训练模型。运行:python train.py

两个阶段:先预训练自编码器,再加上全局核微调。每一步都使用整个评分矩阵。
"""
import torch

from data import load_data
from model import GLocalK

PRETRAIN_EPOCHS = 300
FINETUNE_EPOCHS = 400
LEARNING_RATE = 0.003
LAMBDA_WEIGHT = 70    # 权重的正则系数(论文在 MovieLens-1M 上的设置)
LAMBDA_KERNEL = 0.018  # 局部核的正则系数(同上)
MODEL_PATH = "glocalk.pt"


def squared_error(prediction, ratings):
    """只在有评分的格子上计算误差的平方和。"""
    mask = ratings > 0
    return ((prediction - ratings)[mask] ** 2).sum()


def rmse(prediction, ratings):
    """RMSE:预测评分和真实评分的平均差距,越小越好。预测值先限制在 1~5 分之间。"""
    mask = ratings > 0
    error = prediction.clamp(1, 5)[mask] - ratings[mask]
    return (error ** 2).mean().sqrt().item()


def run_stage(name, model, predict, train, valid, epochs):
    """训练一个阶段。predict 是这个阶段的前向函数。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_rmse = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        prediction = predict(train)
        reg = model.autoencoder.regularization(LAMBDA_WEIGHT, LAMBDA_KERNEL)
        loss = squared_error(prediction, train) + reg  # 和论文一样:误差平方和 + 正则项
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 用验证集挑选最好的模型
        model.eval()
        with torch.no_grad():
            valid_rmse = rmse(predict(train), valid)
        if valid_rmse < best_rmse:
            best_rmse = valid_rmse
            torch.save(model.state_dict(), MODEL_PATH)
        if epoch % 20 == 0:
            print(f"{name} 第 {epoch} 轮  训练 RMSE {rmse(prediction.detach(), train):.4f}  "
                  f"验证 RMSE {valid_rmse:.4f}", flush=True)
    print(f"{name}完成,最好的验证 RMSE {best_rmse:.4f}")
    model.load_state_dict(torch.load(MODEL_PATH))  # 取回这一阶段最好的模型


def main():
    torch.manual_seed(42)
    train, valid, _, _ = load_data()
    model = GLocalK(*train.shape)

    run_stage("预训练", model, model.pretrain_forward, train, valid, PRETRAIN_EPOCHS)
    run_stage("微调", model, model.forward, train, valid, FINETUNE_EPOCHS)
    print(f"训练完成,模型已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
