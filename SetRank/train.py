"""第 3 步:训练模型。运行:python train.py

训练标签是日志中的点击。挑选模型时也只看点击,因为真实系统中不知道 "标准答案"。
"""
import torch

from data import TOP_K, load_data
from model import Pointwise, SetRank

EPOCHS = 8
BATCH_SIZE = 128
LEARNING_RATE = 0.001
MODELS = {"pointwise": Pointwise, "setrank": SetRank}


def list_loss(score, click):
    """列表损失:把一个列表看成一道选择题,被点击的电影应该得到更高的概率。都是 [B, 20]。

    列表中有 n 次点击,每部被点击的电影的目标概率就是 1/n。没有点击的列表损失是 0。
    """
    target = click / click.sum(dim=1, keepdim=True).clamp(min=1)
    return -(target * torch.log_softmax(score, dim=1)).sum(dim=1).mean()


def predict(model, x):
    """给所有列表打分 [列表数, 20]。"""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch) for batch in x.split(1024)])


def ndcg(score, click):
    """NDCG@10:被点击的电影越靠前,分数越高。没有点击的列表不参与计算。"""
    score, click = score[click.sum(dim=1) > 0], click[click.sum(dim=1) > 0]
    discount = 1 / torch.log2(torch.arange(TOP_K) + 2.0)   # 第 1 名 1 分,第 2 名约 0.63 分 ……
    ranked = click.gather(1, score.topk(TOP_K, dim=1).indices)
    ideal = click.sort(dim=1, descending=True).values[:, :TOP_K]
    return ((ranked * discount).sum(dim=1) / (ideal * discount).sum(dim=1)).mean().item()


def train_model(name, model, train, valid):
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_ndcg = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(train["x"])).split(BATCH_SIZE)  # 打乱列表,再分批
        for index in batches:
            loss = list_loss(model(train["x"][index]), train["click"][index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        valid_ndcg = ndcg(predict(model, valid["x"]), valid["click"])
        print(f"{name} 第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 NDCG@10 {valid_ndcg:.4f}", flush=True)
        if valid_ndcg > best_ndcg:
            best_ndcg = valid_ndcg
            torch.save(model.state_dict(), f"{name}.pt")


def main():
    train, valid, _, _ = load_data()
    for name, model_class in MODELS.items():
        torch.manual_seed(42)  # 两个模型用同样的随机种子
        train_model(name, model_class(train["x"].shape[2]), train, valid)
    print("训练完成")


if __name__ == "__main__":
    main()
