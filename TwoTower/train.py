"""第 3 步:训练模型。运行:python train.py

批内负采样:一批有 1024 个 (用户, 电影),对每个用户来说,其他 1023 个用户的电影就是负样本。
好处是电影向量只算一次,不用另外抽样。坏处是热门电影经常出现在批次里,总被当成负样本,
分数会被压得太低。修正方法:分数减去 log(这部电影出现的概率)。
"""
import torch
import torch.nn.functional as F

from data import load_data
from model import TwoTower

EPOCHS = 15
BATCH_SIZE = 1024
TEMPERATURE = 0.1      # 温度:余弦相似度只有 -1~1,除以它把分数差距放大
LEARNING_RATE = 0.003
USE_CORRECTION = True  # 是否修正采样偏差。改成 False 可以看到不修正的效果
MODEL_PATH = "twotower.pt"


def score_all(model, user_x, movie_x):
    """计算每个用户对每部电影的相似度,返回 [用户数, 电影数]。"""
    model.eval()
    with torch.no_grad():
        return model.user_tower(user_x) @ model.movie_tower(movie_x).T


def recall_at_k(scores, seen, target, k):
    """Recall@K:有多少比例的用户,他的目标电影出现在召回的前 K 部里。

    seen 是用户已经喜欢过的电影,不再重复召回。
    """
    scores = scores.clone()
    scores[seen[:, 0], seen[:, 1]] = -float("inf")
    users, movies = target[:, 0], target[:, 1]
    top_k = scores[users].topk(k, dim=1).indices        # [用户数, K]
    hit = (top_k == movies.unsqueeze(1)).any(dim=1)     # 目标电影是否在前 K 部里
    return hit.float().mean().item()


def main():
    torch.manual_seed(42)
    user_x, movie_x, train, valid, _, _ = load_data()

    model = TwoTower(user_x, movie_x)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 每部电影在训练集中出现的概率 [电影数]
    probability = torch.bincount(train[:, 1], minlength=len(movie_x)) / len(train)

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = train[torch.randperm(len(train))].split(BATCH_SIZE)  # 打乱后分批
        for batch in batches:
            users, movies = batch[:, 0], batch[:, 1]
            user_vec = model.user_tower(user_x[users])      # [B, 64]
            movie_vec = model.movie_tower(movie_x[movies])  # [B, 64]
            scores = user_vec @ movie_vec.T / TEMPERATURE   # 第 i 行第 j 列:用户 i 和电影 j [B, B]

            if USE_CORRECTION:
                scores = scores - torch.log(probability[movies])  # 每一列减去对应电影的 log(概率)

            # 同一部电影在批次里可能出现多次,不能把正样本当成负样本,把这些位置去掉
            same = movies.unsqueeze(1) == movies            # [B, B]
            same.fill_diagonal_(False)
            scores = scores.masked_fill(same, -1e9)

            # 第 i 个用户的正样本就是第 i 部电影,在对角线上
            loss = F.cross_entropy(scores, torch.arange(len(batch)))

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        recall = recall_at_k(score_all(model, user_x, movie_x), train, valid, k=50)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
