"""第 3 步:训练模型。运行:python train.py"""
import torch

from data import load_data
from model import Item2Vec

EPOCHS = 20
BATCH_SIZE = 1024
NUM_NEGATIVES = 10
LEARNING_RATE = 0.003
RECENT = 5   # 用最近喜欢的几部电影代表用户,在验证集上选出
MODEL_PATH = "item2vec.pt"


def sample_partners(train):
    """为每条记录随机找一部 "同一个用户喜欢的其他电影",组成训练用的一对。"""
    train = train[torch.argsort(train[:, 0], stable=True)]      # 把同一个用户的记录排在一起
    users = train[:, 0]
    count = torch.bincount(users)                               # 每个用户有几条记录
    start = torch.cumsum(count, dim=0) - count                  # 每个用户的记录从第几行开始
    partner = start[users] + (torch.rand(len(users)) * count[users]).long()  # 随机选该用户的一行
    pairs = torch.stack([train[:, 1], train[partner, 1]], dim=1)             # [记录数, 2]
    return pairs[pairs[:, 0] != pairs[:, 1]]                    # 去掉选到自己的


def score_all(model, seen, num_users):
    """用户向量 = 最近喜欢的 5 部电影的向量之和,再和所有电影算相似度。返回 [用户数, 电影数]。

    seen:[记录数, 2],每行是 (用户, 电影),按时间排序。
    """
    recent = {}
    for user, movie in seen.tolist():
        recent.setdefault(user, []).append(movie)
    with torch.no_grad():
        vectors = model.movie_vectors()                         # [电影数, D]
        user_vectors = torch.zeros(num_users, vectors.shape[1])
        for user, movies in recent.items():
            user_vectors[user] = vectors[movies[-RECENT:]].sum(dim=0)
        return user_vectors @ vectors.T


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

    model = Item2Vec(len(movie_x))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 负样本按热度抽取,热门电影更容易被抽到。0.75 次方是 word2vec 的经验值,让冷门电影也有机会
    popularity = torch.bincount(train[:, 1], minlength=len(movie_x)).float() ** 0.75

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0
        pairs = sample_partners(train)  # 每轮重新抽取配对
        batches = pairs[torch.randperm(len(pairs))].split(BATCH_SIZE)
        for batch in batches:
            negatives = torch.multinomial(popularity, len(batch) * NUM_NEGATIVES, replacement=True)
            loss = model(batch[:, 0], batch[:, 1], negatives.view(len(batch), NUM_NEGATIVES))
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        recall = recall_at_k(score_all(model, train, len(user_x)), train, valid, k=50)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
