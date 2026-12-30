"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn.functional as F

from data import load_data
from model import MultVAE

EPOCHS = 60
BATCH_SIZE = 256      # 这里一条样本是一个用户,不是一条记录
LEARNING_RATE = 0.001
KL_WEIGHT = 0.2       # KL 损失的权重
MODEL_PATH = "multvae.pt"


def likes_matrix(pairs, num_users, num_movies):
    """把 (用户, 电影) 记录变成表格 [用户数, 电影数],喜欢过的位置是 1,其余是 0。"""
    matrix = torch.zeros(num_users, num_movies)
    matrix[pairs[:, 0], pairs[:, 1]] = 1
    return matrix


def score_all(model, likes):
    """返回每个用户对每部电影的分数 [用户数, 电影数]。"""
    model.eval()
    with torch.no_grad():
        return model(likes)[0]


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

    likes = likes_matrix(train, len(user_x), len(movie_x))  # [用户数, 电影数]
    model = MultVAE(len(movie_x))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(likes)).split(BATCH_SIZE)  # 打乱用户,再分批
        for batch in batches:
            x = likes[batch]                                        # [B, 电影数]
            scores, mean, log_var = model(x)
            # 1. 还原损失:喜欢过的电影,概率要大(所有电影的概率之和为 1,互相竞争)
            reconstruction = -(F.log_softmax(scores, dim=1) * x).sum(dim=1).mean()
            # 2. KL 损失:让均值接近 0、方差接近 1,避免退化成普通的自编码器
            kl = -0.5 * (1 + log_var - mean ** 2 - log_var.exp()).sum(dim=1).mean()
            loss = reconstruction + KL_WEIGHT * kl

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        recall = recall_at_k(score_all(model, likes), train, valid, k=50)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
