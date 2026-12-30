"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn.functional as F

from data import load_data
from model import PinSage, find_neighbors

EPOCHS = 15
BATCH_SIZE = 1024
NUM_NEGATIVES = 1024  # 每批随机抽多少部电影当负样本
NUM_NEIGHBORS = 10    # 每部电影看几个邻居
MARGIN = 0.1          # 正样本至少要比负样本高出多少
LEARNING_RATE = 0.001
RECENT = 3            # 用最近喜欢的几部电影代表用户,在验证集上选出
MODEL_PATH = "pinsage.pt"


def likes_matrix(pairs, num_users, num_movies):
    """把 (用户, 电影) 记录变成表格 [用户数, 电影数],喜欢过的位置是 1,其余是 0。"""
    matrix = torch.zeros(num_users, num_movies)
    matrix[pairs[:, 0], pairs[:, 1]] = 1
    return matrix


def next_pairs(train):
    """训练样本:同一个用户先后喜欢的两部电影。返回 [对数, 2]。"""
    train = train[torch.argsort(train[:, 0], stable=True)]  # 把同一个用户的记录排在一起,仍按时间排序
    same_user = train[:-1, 0] == train[1:, 0]               # 相邻两条记录是否属于同一个用户
    return torch.stack([train[:-1, 1], train[1:, 1]], dim=1)[same_user]


def score_all(model, seen, num_users):
    """用户向量 = 最近喜欢的 3 部电影的向量之和,再和所有电影算相似度。返回 [用户数, 电影数]。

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

    neighbor, weight = find_neighbors(likes_matrix(train, len(user_x), len(movie_x)), NUM_NEIGHBORS)
    model = PinSage(movie_x, neighbor, weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    pairs = next_pairs(train)

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = pairs[torch.randperm(len(pairs))].split(BATCH_SIZE)  # 打乱后分批
        for batch in batches:
            negatives = torch.randint(len(movie_x), (NUM_NEGATIVES,))
            vectors = model.movie_vectors()                                  # 所有电影的向量 [电影数, D]
            query, positive = vectors[batch[:, 0]], vectors[batch[:, 1]]     # 各 [B, D]
            pos_score = (query * positive).sum(dim=1, keepdim=True)          # [B, 1]
            neg_score = query @ vectors[negatives].T                         # [B, 负样本数]
            # 间隔损失:正样本要比负样本至少高出 MARGIN,已经做到的就不再管
            loss = F.relu(neg_score - pos_score + MARGIN).mean()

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
