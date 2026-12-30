"""第 3 步:训练模型。运行:python train.py"""
import torch
import torch.nn.functional as F

from data import load_data
from model import MIND

EPOCHS = 10
BATCH_SIZE = 1024
NUM_NEGATIVES = 1024  # 每批随机抽多少部电影当负样本
TEMPERATURE = 0.1     # 温度:余弦相似度只有 -1~1,除以它把分数差距放大
LEARNING_RATE = 0.003
MODEL_PATH = "mind.pt"


def score_all(model, user_x, dataset):
    """计算每条样本的用户对每部电影的相似度,返回 [样本数, 电影数 + 1]。"""
    user, history, _ = dataset
    model.eval()
    with torch.no_grad():
        movie_vec = model.movie_vector(torch.arange(model.movie_table.num_embeddings))  # [电影数 + 1, D]
        scores = []
        for index in torch.arange(len(user)).split(BATCH_SIZE):
            user_vec = model.user_vector(user_x[user[index]], history[index])
            each = torch.matmul(user_vec, movie_vec.T)                # 每个兴趣的分数 [B, 4, 电影数 + 1]
            scores.append(each.max(dim=1).values)                     # 取最高分 [B, 电影数 + 1]
    return torch.cat(scores)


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
    top_k = scores.topk(k, dim=1).indices                          # [用户数, K]
    return (top_k == movie.unsqueeze(1)).any(dim=1).float().mean().item()


def main():
    torch.manual_seed(42)
    user_x, genre, train, valid, _, _ = load_data()
    user, history, movie = train

    model = MIND((user_x.max(dim=0).values + 1).tolist(), num_movies=len(genre) - 1,
                 history_len=history.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_recall = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(user)).split(BATCH_SIZE)  # 打乱样本序号,再分批
        for index in batches:
            # 随机抽一些电影当负样本(可能碰巧抽到喜欢的,概率很小,忽略)
            negatives = torch.randint(1, len(genre), (NUM_NEGATIVES,))
            pos_vec = model.movie_vector(movie[index])          # [B, D]
            neg_vec = model.movie_vector(negatives)             # [负样本数, D]
            user_vec = model.user_vector(user_x[user[index]], history[index])  # [B, 4, D]

            # 标签感知注意力:目标电影和哪个兴趣越像,这个兴趣的权重越大
            match = torch.bmm(user_vec, pos_vec.unsqueeze(2)).squeeze(2)              # [B, 4]
            match = match.masked_fill((user_vec == 0).all(dim=2), -1e9)               # 不用多余的兴趣
            weight = torch.softmax(match / TEMPERATURE, dim=1)                        # [B, 4]
            user_vec = (weight.unsqueeze(2) * user_vec).sum(dim=1)                    # [B, D]

            pos_score = (user_vec * pos_vec).sum(dim=1, keepdim=True)  # [B, 1]
            neg_score = user_vec @ neg_vec.T                           # [B, 负样本数]
            scores = torch.cat([pos_score, neg_score], dim=1) / TEMPERATURE

            # 看成多分类问题:正样本在第 0 列,所以正确答案都是 0
            labels = torch.zeros(len(index), dtype=torch.long)
            loss = F.cross_entropy(scores, labels)

            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        scores = remove_seen(score_all(model, user_x, valid), [train], valid[0])
        recall = recall_at_k(scores, valid[2], k=50)
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 Recall@50 {recall:.4f}", flush=True)
        if recall > best_recall:
            best_recall = recall
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证 Recall@50 {best_recall:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
