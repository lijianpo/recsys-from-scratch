"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn.functional as F

from data import load_data
from model import FMRecall

EPOCHS = 15
BATCH_SIZE = 1024
NUM_NEGATIVES = 1024  # 每批随机抽多少部电影当负样本
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5   # 正则强度,避免过拟合
MODEL_PATH = "fmrecall.pt"


def score_all(model, user_x, movie_x):
    """计算每个用户对每部电影的分数,返回 [用户数, 电影数]。"""
    model.eval()
    with torch.no_grad():
        return model.user_vector(user_x) @ model.movie_vector(movie_x).T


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

    model = FMRecall(user_x, movie_x)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = train[torch.randperm(len(train))].split(BATCH_SIZE)  # 打乱后分批
        for batch in batches:
            users, movies = batch[:, 0], batch[:, 1]
            # 随机抽一些电影当负样本(可能碰巧抽到喜欢的,概率很小,忽略)
            negatives = torch.randint(len(movie_x), (NUM_NEGATIVES,))
            user_vec = model.user_vector(user_x[users])                # [B, D + 1]
            pos_vec = model.movie_vector(movie_x[movies])              # [B, D + 1]
            neg_vec = model.movie_vector(movie_x[negatives])           # [负样本数, D + 1]

            pos_score = (user_vec * pos_vec).sum(dim=1, keepdim=True)  # [B, 1]
            neg_score = user_vec @ neg_vec.T                           # [B, 负样本数]
            scores = torch.cat([pos_score, neg_score], dim=1)

            # 看成多分类问题:正样本在第 0 列,所以正确答案都是 0
            loss = F.cross_entropy(scores, torch.zeros(len(batch), dtype=torch.long))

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
