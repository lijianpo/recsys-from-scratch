"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn.functional as F

from data import load_data, pad
from model import BERT4Rec

EPOCHS = 40
BATCH_SIZE = 128
LEARNING_RATE = 0.001
MASK_PROB = 0.2  # 每部电影有 20% 的概率被遮住(论文在 MovieLens-1M 上的设置)
MODEL_PATH = "bert4rec.pt"


def make_eval_data(sequences, end, mask_id):
    """验证和测试的数据:输入是 sequence[:end] 再加一个 [MASK],目标是 sequence[end]。"""
    inputs = torch.tensor([pad(s[:end] + [mask_id]) for s in sequences])
    targets = torch.tensor([s[end] for s in sequences])
    return inputs, targets


def random_mask(batch, mask_id):
    """随机把 20% 的电影换成 [MASK]。返回新的输入,以及答案(0 表示这个位置不用猜)。"""
    masked = (torch.rand(batch.shape) < MASK_PROB) & (batch > 0)
    inputs = batch.masked_fill(masked, mask_id)
    targets = batch.masked_fill(~masked, 0)
    return inputs, targets


def evaluate(model, inputs, targets, k=10):
    """计算 HR@10 和 NDCG@10。目标电影和全部电影一起排序(看过的除外)。

    HR@10:   目标电影排进前 10 的用户比例
    NDCG@10: 排得越靠前得分越高。第 1 名得 1 分,第 2 名约 0.63 分 ……,没进前 10 得 0 分
    """
    model.eval()
    ranks = []
    with torch.no_grad():
        for batch, target in zip(inputs.split(256), targets.split(256)):
            scores = model.score(model(batch)[:, -1])   # 用最后一个位置的输出打分
            scores[:, 0] = -float("inf")                 # 编号 0 是填充,不是电影
            scores.scatter_(1, batch, -float("inf"))     # 看过的电影不再推荐
            target_score = scores.gather(1, target.unsqueeze(1))
            ranks.append((scores > target_score).sum(dim=1))  # 排在目标前面的电影数,0 表示第 1 名
    ranks = torch.cat(ranks)
    hr = (ranks < k).float().mean().item()
    ndcg = ((ranks < k) / torch.log2(ranks + 2.0)).mean().item()
    return hr, ndcg


def main():
    torch.manual_seed(42)
    sequences, num_movies, _ = load_data()

    model = BERT4Rec(num_movies)
    train = torch.tensor([pad(s[:-2]) for s in sequences])     # 训练数据:去掉最后两部
    valid = make_eval_data(sequences, -2, model.mask_id)       # 预测倒数第 2 部
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_ndcg = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(train)).split(BATCH_SIZE)
        for index in batches:
            # 每一轮遮住的位置都不同,相当于不断出新的完形填空题
            inputs, targets = random_mask(train[index], model.mask_id)
            output = model(inputs)                  # [B, MAX_LEN, dim]
            mask = targets > 0                      # 只在被遮住的位置计算损失
            scores = model.score(output[mask])      # [被遮住的位置数, 电影数 + 2]
            loss = F.cross_entropy(scores, targets[mask])

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        hr, ndcg = evaluate(model, *valid)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 HR@10 {hr:.4f}  NDCG@10 {ndcg:.4f}", flush=True)
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 NDCG@10 {best_ndcg:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
