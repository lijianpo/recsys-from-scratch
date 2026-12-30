"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn.functional as F

from data import load_data
from model import LightGCN, build_graph

EPOCHS = 20
BATCH_SIZE = 8192     # 每一步都要在整张图上传播,所以批次大一些,步数少一些
LEARNING_RATE = 0.02
WEIGHT_DECAY = 1e-6   # 正则强度,避免过拟合
MODEL_PATH = "lightgcn.pt"


def score_all(model):
    """计算每个用户对每部电影的分数,返回 [用户数, 电影数]。"""
    model.eval()
    with torch.no_grad():
        user_vec, movie_vec = model()
        return user_vec @ movie_vec.T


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

    graph = build_graph(train, len(user_x), len(movie_x))
    model = LightGCN(graph, len(user_x), len(movie_x))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = train[torch.randperm(len(train))].split(BATCH_SIZE)  # 打乱后分批
        for batch in batches:
            users, positives = batch[:, 0], batch[:, 1]
            # 每个正样本配 1 部随机电影(可能碰巧抽到喜欢的,概率很小,忽略)
            negatives = torch.randint(len(movie_x), (len(batch),))

            user_vec, movie_vec = model()                                      # 传播一次,得到所有向量
            pos_score = (user_vec[users] * movie_vec[positives]).sum(dim=1)    # [B]
            neg_score = (user_vec[users] * movie_vec[negatives]).sum(dim=1)    # [B]
            loss = -F.logsigmoid(pos_score - neg_score).mean()  # BPR 损失:喜欢的要比没看过的分数高

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        recall = recall_at_k(score_all(model), train, valid, k=50)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
