"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data
from model import TDM
from train import BATCH_SIZE, MODEL_PATH, beam_search, recall_at_k, remove_seen, score_all


def main():
    _, genre, train, valid, test, titles = load_data()
    user, history, movie = test

    # 加载训练好的模型
    model = TDM(num_movies=len(genre) - 1)
    model.load_state_dict(torch.load(MODEL_PATH))
    # 测试之前用户已经喜欢过的电影(训练集 + 验证集)不再召回
    scores = remove_seen(score_all(model, test), [train, valid], user)  # [用户数, 电影数 + 1]

    # 对照方法:热门推荐。电影的分数 = 被喜欢的次数,对所有用户都一样
    popularity = torch.bincount(torch.cat([train[2], valid[2]]), minlength=len(genre)).float()
    popular_scores = remove_seen(popularity.expand(len(user), -1), [train, valid], user)

    # 1. 整体效果
    print("测试集        TDM     热门推荐")
    for k in [10, 50, 100]:
        print(f"Recall@{k:<4}  {recall_at_k(scores, movie, k):.4f}  "
              f"{recall_at_k(popular_scores, movie, k):.4f}")

    # 2. 树检索和 "给所有电影打分" 的比较
    with torch.no_grad():
        num_scored = beam_search(model, history[:1])[2]
        full = torch.cat([model(model.user_vector(h), model.leaf.expand(len(h), -1))
                          for h in history.split(BATCH_SIZE // 4)])                  # [用户数, 电影数 + 1]
    full = remove_seen(full, [train, valid], user)
    print(f"\n每个用户打分的节点数:树检索 {num_scored},全部电影 {len(genre) - 1}")
    print(f"给所有电影打分的 Recall@50:{recall_at_k(full, movie, 50):.4f}")

    # 3. 看一个用户的召回结果
    print("\n第 1 个测试用户最近喜欢的 5 部电影:")
    for i in history[0, -5:].tolist():
        print("  ", titles[i])
    print("为他召回的前 10 部电影:")
    for i in scores[0].topk(10).indices.tolist():
        print("  ", titles[i])



if __name__ == "__main__":
    main()
