"""第 4 步:在测试集上评估。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import recent_matrix
from train import MODEL_PATH, recall_at_k


def main():
    user_x, movie_x, train, valid, test, movies = load_data()
    seen = torch.cat([train, valid])  # 测试之前用户已经喜欢过的电影

    # 相似度来自训练集;用户的历史使用测试之前的全部行为
    saved = torch.load(MODEL_PATH)
    similarity = saved["similarity"]                                            # [电影数, 电影数]
    history = recent_matrix(seen, len(user_x), len(movie_x), saved["recent"])  # [用户数, 电影数]
    scores = history @ similarity                                               # [用户数, 电影数]

    # 对照方法:热门推荐。电影的分数 = 被喜欢的次数,对所有用户都一样
    popularity = torch.bincount(seen[:, 1], minlength=len(movie_x)).float()
    popular_scores = popularity.expand(len(user_x), -1)

    # 1. 整体效果
    print("测试集        Swing   热门推荐")
    for k in [10, 50, 100]:
        recall = recall_at_k(scores, seen, test, k)
        popular = recall_at_k(popular_scores, seen, test, k)
        print(f"Recall@{k:<4}  {recall:<6.4f}  {popular:.4f}")

    # 2. 看看学到的相似度:和某部电影最相似的 5 部
    for title in ["Toy Story (1995)", "Star Wars: Episode IV - A New Hope (1977)", "Scream (1996)"]:
        i = movies.index[movies["title"] == title][0]
        similar = similarity[i].topk(5).indices.tolist()
        print(f"\n和《{title}》最相似的 5 部电影:")
        for j in similar:
            print("  ", movies["title"][j], "|", movies["genres"][j])

    # 3. 看一个用户的召回结果
    user = 0
    history = seen[seen[:, 0] == user][:, 1]
    print(f"\n第 {user} 个用户最近喜欢的 5 部电影:")
    for i in history[-5:].tolist():
        print("  ", movies["title"][i], "|", movies["genres"][i])

    scores[user, history] = -float("inf")  # 不重复召回看过的
    print("为他召回的前 10 部电影:")
    for i in scores[user].topk(10).indices.tolist():
        print("  ", movies["title"][i], "|", movies["genres"][i])


if __name__ == "__main__":
    main()
