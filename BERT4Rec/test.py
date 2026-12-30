"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import BERT4Rec
from train import MODEL_PATH, evaluate, make_eval_data


class Popular(torch.nn.Module):
    """对照方法:热门推荐。每部电影的分数 = 被看过的次数,对所有用户都一样。"""

    def __init__(self, sequences, num_classes):
        super().__init__()
        movies = torch.tensor([m for s in sequences for m in s[:-1]])  # 测试前看过的
        self.count = torch.bincount(movies, minlength=num_classes).float()

    def forward(self, batch):
        return self.count.repeat(len(batch), 1, 1)  # 每个位置的 "输出" 就是热度:[B, 1, 电影数]

    def score(self, output):
        return output


def main():
    sequences, num_movies, titles = load_data()

    # 加载训练好的模型
    model = BERT4Rec(num_movies)
    model.load_state_dict(torch.load(MODEL_PATH))
    test = make_eval_data(sequences, -1, model.mask_id)  # 用最后一部之前的电影,预测最后一部

    # 1. 整体效果
    num_classes = model.movie_embedding.num_embeddings
    print("测试集         BERT4Rec   热门推荐")
    hr, ndcg = evaluate(model, *test)
    popular_hr, popular_ndcg = evaluate(Popular(sequences, num_classes), *test)
    print(f"HR@10       {hr:.4f}    {popular_hr:.4f}")
    print(f"NDCG@10     {ndcg:.4f}    {popular_ndcg:.4f}")

    # 2. 看一个用户的推荐结果
    user = 0
    inputs, targets = test[0][user:user + 1], test[1][user]
    print(f"\n第 {user} 个用户最近看的 5 部电影:")
    for i in [i for i in inputs[0].tolist() if 0 < i <= num_movies][-5:]:
        print("  ", titles[i])
    model.eval()
    with torch.no_grad():
        scores = model.score(model(inputs)[:, -1])[0]
    scores[0] = -float("inf")
    scores[inputs[0]] = -float("inf")  # 看过的不推荐
    print(f"推荐的前 10 部(他真正看的下一部是 {titles[targets]}):")
    for i in scores.topk(10).indices.tolist():
        print("  ", titles[i], " <-- 猜中了" if i == targets else "")


if __name__ == "__main__":
    main()
