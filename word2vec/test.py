"""第 4 步:测试学到的词向量。运行:python test.py(先运行 train.py)"""
import torch

from data import load_data, load_questions
from model import Word2Vec
from train import MODEL_PATH


def answer(vectors, a, b, c, use_analogy=True):
    """a 对 b,相当于 c 对谁?返回每道题的答案编号。a、b、c:[题数]。

    如果 国家 - 首都 的方向都差不多,那么 b - a + c 就应该落在答案附近。
    use_analogy=False 是对照方法:不做加减,直接找和 c 最相似的词。
    """
    query = vectors[b] - vectors[a] + vectors[c] if use_analogy else vectors[c]  # [题数, D]
    scores = query @ vectors.T                                                   # [题数, 词数]
    for known in (a, b, c):  # 题目中已有的三个词不能作为答案
        scores[torch.arange(len(a)), known] = -float("inf")
    return scores.argmax(dim=1)


def main():
    _, _, words, _ = load_data()
    word_id = {word: i for i, word in enumerate(words)}

    # 加载训练好的模型
    model = Word2Vec(len(words))
    model.load_state_dict(torch.load(MODEL_PATH))
    vectors = model.word_vectors().detach()  # [词数, D]

    # 1. 词类比题的正确率:要在全部词中恰好选中答案才算对
    print("题目类别                      题数   word2vec  只找和 c 相似的")
    total, right, right_simple = 0, 0, 0
    for name, rows in load_questions(words).items():
        a, b, c, d = rows.T
        hit = (answer(vectors, a, b, c) == d).sum().item()
        hit_simple = (answer(vectors, a, b, c, use_analogy=False) == d).sum().item()
        print(f"{name:<28}{len(rows):>6}   {hit / len(rows):.4f}    {hit_simple / len(rows):.4f}")
        total, right, right_simple = total + len(rows), right + hit, right_simple + hit_simple
    print(f"{'total':<28}{total:>6}   {right / total:.4f}    {right_simple / total:.4f}")

    # 2. 和某个词最相似的 5 个词
    print()
    for word in ["king", "computer", "france", "music", "three"]:
        similar = (vectors @ vectors[word_id[word]]).topk(6).indices.tolist()[1:]  # 第 1 个是它自己
        print(f"和 {word} 最相似的词:", ", ".join(words[i] for i in similar))

    # 3. 几道例题
    print()
    for a, b, c in [("man", "king", "woman"), ("france", "paris", "japan"), ("big", "bigger", "small")]:
        i = answer(vectors, *[torch.tensor([word_id[word]]) for word in (a, b, c)]).item()
        print(f"{b} - {a} + {c} = {words[i]}")


if __name__ == "__main__":
    main()
