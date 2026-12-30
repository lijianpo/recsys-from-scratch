"""第 3 步:训练模型。运行:python train.py

和 DSSM 不同,NCF 把问题看成二分类:喜欢的电影标签为 1,随机抽的电影标签为 0。
"""
import torch
import torch.nn as nn

from data import load_data
from model import NCF

EPOCHS = 10
BATCH_SIZE = 1024
NUM_NEGATIVES = 4  # 每个正样本配 4 个负样本(和论文相同)
LEARNING_RATE = 0.001
MODEL_PATH = "ncf.pt"


def score_all(model, num_users, num_movies):
    """计算每个用户对每部电影的分数,返回 [用户数, 电影数]。每一对都要过一遍网络。"""
    model.eval()
    movies = torch.arange(num_movies)
    scores = []
    with torch.no_grad():
        for users in torch.arange(num_users).split(100):  # 每次算 100 个用户
            pair_user = users.repeat_interleave(num_movies)   # 每个用户重复 "电影数" 次
            pair_movie = movies.repeat(len(users))            # 每个用户都配上全部电影
            scores.append(model(pair_user, pair_movie).view(len(users), num_movies))
    return torch.cat(scores)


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

    model = NCF(len(user_x), len(movie_x))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = train[torch.randperm(len(train))].split(BATCH_SIZE)  # 打乱后分批
        for batch in batches:
            users, movies = batch[:, 0], batch[:, 1]
            # 每个用户随机抽 4 部电影当负样本(可能碰巧抽到喜欢的,概率很小,忽略)
            negatives = torch.randint(len(movie_x), (len(batch) * NUM_NEGATIVES,))
            all_users = torch.cat([users, users.repeat(NUM_NEGATIVES)])       # [5B]
            all_movies = torch.cat([movies, negatives])                       # [5B]
            labels = torch.cat([torch.ones(len(batch)), torch.zeros(len(negatives))])

            loss = loss_fn(model(all_users, all_movies), labels)
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        recall = recall_at_k(score_all(model, len(user_x), len(movie_x)), train, valid, k=50)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
