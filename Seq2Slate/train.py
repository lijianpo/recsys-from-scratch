"""第 3 步:训练模型。运行:python train.py

训练标签是日志中的点击。挑选模型时也只看点击,因为真实系统中不知道 "标准答案"。
"""
import torch

from data import TOP_K, load_data
from model import Pointwise, Seq2Slate

EPOCHS = 8
BATCH_SIZE = 128
LEARNING_RATE = 0.001
MODELS = {"pointwise": Pointwise, "seq2slate": Seq2Slate}


def list_loss(score, click):
    """列表损失:把一个列表看成一道选择题,被点击的电影应该得到更高的概率。都是 [B, 20]。

    列表中有 n 次点击,每部被点击的电影的目标概率就是 1/n。没有点击的列表损失是 0。
    """
    target = click / click.sum(dim=1, keepdim=True).clamp(min=1)
    return -(target * torch.log_softmax(score, dim=1)).sum(dim=1).mean()


def step_loss(order, step_scores, click):
    """Seq2Slate 的损失:每一步都是一道选择题,应该从剩下的候选中选出被点击的。

    order:[B, 20],step_scores:[B, 20, 20],click:[B, 20]
    """
    log_prob = torch.log_softmax(step_scores, dim=2)              # [B, 20, 20]
    remaining = click.clone()                                     # 还没被选走的点击 [B, 20]
    loss = 0
    for t in range(order.shape[1]):
        count = remaining.sum(dim=1, keepdim=True).clamp(min=1)   # 还剩几个点击
        loss = loss - (remaining / count * log_prob[:, t]).sum(dim=1).mean()
        remaining = remaining.scatter(1, order[:, t:t + 1], 0.0)  # 第 t 步选走的不再是目标
    return loss / order.shape[1]


def compute_loss(model, x, click):
    if isinstance(model, Pointwise):
        return list_loss(model(x), click)
    order, step_scores = model(x, sample=True)
    return step_loss(order, step_scores, click)


def predict_order(model, x):
    """返回每个列表的新顺序 [列表数, 20]。"""
    model.eval()
    with torch.no_grad():
        if isinstance(model, Pointwise):
            return model(x).argsort(dim=1, descending=True)
        return torch.cat([model(batch)[0] for batch in x.split(1024)])


def ndcg(order, click):
    """NDCG@10:被点击的电影越靠前,分数越高。没有点击的列表不参与计算。"""
    order, click = order[click.sum(dim=1) > 0], click[click.sum(dim=1) > 0]
    discount = 1 / torch.log2(torch.arange(TOP_K) + 2.0)   # 第 1 名 1 分,第 2 名约 0.63 分 ……
    ranked = click.gather(1, order[:, :TOP_K])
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
            loss = compute_loss(model, train["x"][index], train["click"][index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        valid_ndcg = ndcg(predict_order(model, valid["x"]), valid["click"])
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
