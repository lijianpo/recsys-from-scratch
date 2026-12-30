"""第 3 步:训练模型。运行:python train.py"""
import torch

from data import load_data
from model import DeepWalk

EPOCHS = 10
BATCH_SIZE = 4096
NUM_NEGATIVES = 10
LEARNING_RATE = 0.003
WALKS_PER_MOVIE = 10  # 每轮从每部电影出发走几条路径
WALK_LENGTH = 10      # 每条路径有几部电影
WINDOW = 3            # 路径中相距多远以内算 "上下文"
RECENT = 3            # 用最近喜欢的几部电影代表用户,在验证集上选出
MODEL_PATH = "deepwalk.pt"


def build_edges(train):
    """建图:同一个用户先后喜欢的两部电影之间连一条边。返回 [边数, 2],每行是 (起点, 终点)。

    很多人都这样连续看过的两部电影,之间会有很多条重复的边,游走时更容易走到。
    """
    train = train[torch.argsort(train[:, 0], stable=True)]  # 把同一个用户的记录排在一起,仍按时间排序
    same_user = train[:-1, 0] == train[1:, 0]               # 相邻两条记录是否属于同一个用户
    edges = torch.stack([train[:-1, 1], train[1:, 1]], dim=1)[same_user]
    edges = torch.cat([edges, edges.flip(dims=[1])])    # 没有方向:每条边再加一条反过来的
    return edges[torch.argsort(edges[:, 0])]            # 按起点排序,方便查找


def random_walks(edges, num_movies):
    """从每部电影出发,沿着边随机走若干步。返回 [路径数, WALK_LENGTH]。"""
    count = torch.bincount(edges[:, 0], minlength=num_movies)  # 每部电影有几条出边
    start = torch.cumsum(count, dim=0) - count                 # 每部电影的边从第几行开始
    current = torch.arange(num_movies).repeat(WALKS_PER_MOVIE)
    path = [current]
    for _ in range(WALK_LENGTH - 1):
        pick = start[current] + (torch.rand(len(current)) * count[current]).long()  # 随机选一条出边
        pick = pick.clamp(max=len(edges) - 1)
        current = torch.where(count[current] > 0, edges[pick, 1], current)          # 没有出边就停在原地
        path.append(current)
    return torch.stack(path, dim=1)


def make_pairs(walks):
    """把每条路径看成一句话,相距不超过 WINDOW 的两部电影组成一对。返回 [对数, 2]。"""
    pairs = []
    for distance in range(1, WINDOW + 1):
        left, right = walks[:, :-distance].flatten(), walks[:, distance:].flatten()
        pairs += [torch.stack([left, right], dim=1), torch.stack([right, left], dim=1)]
    pairs = torch.cat(pairs)
    return pairs[pairs[:, 0] != pairs[:, 1]]  # 去掉自己和自己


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

    model = DeepWalk(len(movie_x))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    edges = build_edges(train)  # [边数, 2]
    # 负样本按热度抽取。0.75 次方是 word2vec 的经验值,让冷门电影也有机会
    popularity = torch.bincount(train[:, 1], minlength=len(movie_x)).float() ** 0.75

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = make_pairs(random_walks(edges, len(movie_x)))        # 每轮重新游走
        batches = batches[torch.randperm(len(batches))].split(BATCH_SIZE)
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
