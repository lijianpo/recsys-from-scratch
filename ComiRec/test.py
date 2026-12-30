"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import ComiRec, diversify
from train import MODEL_PATH, recall_at_k, remove_seen, score_all


def main():
    _, genre, train, valid, test, titles = load_data()
    user, history, movie = test

    # 加载训练好的模型
    model = ComiRec(num_movies=len(genre) - 1, history_len=history.shape[1])
    model.load_state_dict(torch.load(MODEL_PATH))
    # 测试之前用户已经喜欢过的电影(训练集 + 验证集)不再召回
    scores = remove_seen(score_all(model, test), [train, valid], user)  # [用户数, 电影数 + 1]

    # 对照方法:热门推荐。电影的分数 = 被喜欢的次数,对所有用户都一样
    popularity = torch.bincount(torch.cat([train[2], valid[2]]), minlength=len(genre)).float()
    popular_scores = remove_seen(popularity.expand(len(user), -1), [train, valid], user)

    # 1. 整体效果
    print("测试集        ComiRec    热门推荐")
    for k in [10, 50, 100]:
        print(f"Recall@{k:<4}  {recall_at_k(scores, movie, k):.4f}  "
              f"{recall_at_k(popular_scores, movie, k):.4f}")

    # 2. 多样性控制:权重越大,推荐的类型越丰富,但可能不那么准
    #    多样性 = 从推荐的 50 部中任取两部,类型不同的概率
    print("\n多样性权重   Recall@50   多样性")
    for weight in [0, 0.05, 0.1, 0.2, 0.5]:
        top = diversify(scores, genre, k=50, diversity_weight=weight)            # [用户数, 50]
        recall = (top == movie.unsqueeze(1)).any(dim=1).float().mean().item()
        g = genre[top]                                                           # [用户数, 50]
        different = (g.unsqueeze(1) != g.unsqueeze(2)).float().sum(dim=(1, 2)) / (50 * 49)
        print(f"{weight:<10}   {recall:.4f}      {different.mean():.4f}")

    # 3. 看一个用户的多个兴趣分别召回了什么
    print("\n第 1 个测试用户最近喜欢的 10 部电影:")
    for i in history[0, -10:].tolist():
        print("  ", titles[i])
    with torch.no_grad():
        interests = model.user_vector(history[:1])[0]              # [4, D]
        each = interests @ model.movie_vector(torch.arange(len(genre))).T  # [4, 电影数 + 1]
    each = each.masked_fill(scores[0].isinf(), -float("inf"))              # 不重复召回看过的
    for n in range(len(each)):
        print(f"兴趣 {n + 1} 召回的前 5 部:")
        for i in each[n].topk(5).indices.tolist():
            print("  ", titles[i])



if __name__ == "__main__":
    main()
