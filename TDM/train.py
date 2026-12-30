"""第 3 步:训练模型。运行:python train.py

训练样本:用户喜欢一部电影,就认为他也喜欢这部电影在每一层的祖先(正样本);
同一层随机抽的其他节点是负样本。这样每一层都学会 "往哪边走"。
"""
import torch
import torch.nn.functional as F

from data import load_data
from model import DEPTH, TDM, ancestor, build_tree

EPOCHS = 6
BATCH_SIZE = 1024
NUM_NEGATIVES = 10  # 每一层抽几个负样本
BEAM_SIZE = 200     # 检索时每一层保留几个节点
LEARNING_RATE = 0.001
MODEL_PATH = "tdm.pt"


def movie_vectors(user, movie, num_movies):
    """只用于建树的电影向量:对 "用户 x 电影" 的表格做矩阵分解(SVD)。返回 [电影数 + 1, 32]。"""
    likes = torch.zeros(int(user.max()) + 1, num_movies + 1)
    likes[user, movie] = 1
    likes = likes / torch.sqrt(likes.sum(dim=0).clamp(min=1))  # 降低热门电影的影响
    return torch.svd_lowrank(likes, q=32)[2]


def beam_search(model, history):
    """从根开始逐层往下找。返回叶子节点 [B, BEAM_SIZE]、分数 [B, BEAM_SIZE] 和打过分的节点数。"""
    exists = torch.zeros(model.node_table.num_embeddings, dtype=torch.bool)
    for level in range(DEPTH + 1):
        exists[ancestor(model.leaf[1:], level)] = True          # 有些位置是空的,没有电影
    user_vec = model.user_vector(history)                       # [B, D]
    nodes = torch.zeros(len(history), 1, dtype=torch.long)      # 从根开始 [B, 1]
    num_scored = 0
    for _ in range(DEPTH):
        nodes = torch.cat([2 * nodes + 1, 2 * nodes + 2], dim=1)            # 所有孩子
        score = model(user_vec, nodes).masked_fill(~exists[nodes], -float("inf"))
        num_scored += nodes.shape[1]
        score, index = score.topk(min(BEAM_SIZE, nodes.shape[1]), dim=1)    # 只保留最好的
        nodes = nodes.gather(1, index)
    return nodes, score, num_scored


def score_all(model, dataset):
    """检索到的电影填上分数,没检索到的是负无穷。返回 [样本数, 电影数 + 1]。"""
    _, history, _ = dataset
    movie_of_leaf = torch.zeros(model.node_table.num_embeddings, dtype=torch.long)
    movie_of_leaf[model.leaf[1:]] = torch.arange(1, len(model.leaf))
    model.eval()
    result = []
    with torch.no_grad():
        for h in history.split(BATCH_SIZE):
            nodes, score, _ = beam_search(model, h)
            scores = torch.full((len(h), len(model.leaf)), -float("inf"))
            result.append(scores.scatter(1, movie_of_leaf[nodes], score))
    return torch.cat(result)


def remove_seen(scores, history_sets, user):
    """用户已经喜欢过的电影不再重复召回,把它们的分数设为负无穷。"""
    scores = scores.clone()
    scores[:, 0] = -float("inf")  # 0 是填充,不是真实的电影
    num_users = max(int(u.max()) for u in [user] + [d[0] for d in history_sets]) + 1
    seen = torch.zeros(num_users, scores.shape[1], dtype=torch.bool)  # 第 u 行第 m 列:用户 u 是否喜欢过电影 m
    for u, _, movie in history_sets:
        seen[u, movie] = True
    return scores.masked_fill(seen[user], -float("inf"))


def recall_at_k(scores, movie, k):
    """Recall@K:有多少比例的用户,他的目标电影出现在召回的前 K 部里。"""
    value, top_k = scores.topk(k, dim=1)                           # [用户数, K]
    hit = (top_k == movie.unsqueeze(1)) & value.isfinite()         # 分数是负无穷的不算召回
    return hit.any(dim=1).float().mean().item()


def main():
    torch.manual_seed(42)
    _, genre, train, valid, _, _ = load_data()
    user, history, movie = train

    model = TDM(num_movies=len(genre) - 1)
    model.leaf.copy_(build_tree(movie_vectors(user, movie, len(genre) - 1)))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # 每一层实际存在的节点,用来抽负样本
    level_nodes = [ancestor(model.leaf[1:], level).unique() for level in range(1, DEPTH + 1)]

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(user)).split(BATCH_SIZE)  # 打乱样本序号,再分批
        for index in batches:
            leaf = model.leaf[movie[index]]                    # [B]
            nodes, labels = [], []
            for level, candidates in enumerate(level_nodes, start=1):
                positive = ancestor(leaf, level).unsqueeze(1)                               # [B, 1]
                pick = torch.randint(len(candidates), (len(index), NUM_NEGATIVES))
                nodes.append(torch.cat([positive, candidates[pick]], dim=1))                # [B, 1 + 负样本数]
                labels.append((nodes[-1] == positive).float())  # 上层节点少,可能抽到正样本,标签仍为 1
            nodes, labels = torch.cat(nodes, dim=1), torch.cat(labels, dim=1)               # [B, 层数 x (1 + 负样本数)]

            scores = model(model.user_vector(history[index]), nodes)
            loss = F.binary_cross_entropy_with_logits(scores, labels)

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        scores = remove_seen(score_all(model, valid), [train], valid[0])
        recall = recall_at_k(scores, valid[2], k=50)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
