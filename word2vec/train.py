"""第 3 步:训练模型。运行:python train.py"""
import torch

from data import load_data
from model import Word2Vec

EPOCHS = 5
SEGMENT = 2000        # 每个批次是连续的 2000 个词,大约能组成 1.2 万对
WINDOW = 5            # 相距不超过几个词算 "上下文"
NUM_NEGATIVES = 5
LEARNING_RATE = 0.001  # 在 0.001、0.002、0.005 中按验证损失选出
SUBSAMPLE = 1e-4      # 高频词降采样的阈值,越小丢得越多
MODEL_PATH = "word2vec.pt"


def subsample(text, count):
    """随机丢掉一部分高频词。the、of 这样的词到处都是,提供不了多少信息。

    出现频率为 f 的词,保留的概率是 sqrt(阈值 / f),超过 1 就是一定保留。
    """
    frequency = count / count.sum()                      # [词数]
    keep_prob = (SUBSAMPLE / frequency).sqrt()           # [词数]
    return text[torch.rand(len(text)) < keep_prob[text]]


def make_pairs(text):
    """把一段文本变成 (中心词, 上下文词)。返回 [对数, 2]。

    每个中心词的窗口大小从 1~WINDOW 中随机选,所以离得越近的词,被选中的机会越多。
    """
    window = torch.randint(1, WINDOW + 1, (len(text),))  # 每个词作为中心词时的窗口大小
    pairs = []
    for distance in range(1, WINDOW + 1):
        left, right = text[:-distance], text[distance:]  # 所有相距 distance 的两个词
        left_ok = window[:-distance] >= distance         # 左边的词作中心词时,窗口够不够大
        right_ok = window[distance:] >= distance
        pairs += [torch.stack([left, right], dim=1)[left_ok],
                  torch.stack([right, left], dim=1)[right_ok]]
    return torch.cat(pairs)


def sample_negatives(noise, num_pairs):
    """为每一对随机抽几个词作为负样本。返回 [对数, 负样本数]。"""
    return torch.multinomial(noise, num_pairs * NUM_NEGATIVES, replacement=True).view(num_pairs, -1)


def main():
    torch.manual_seed(42)
    train, valid, words, count = load_data()

    model = Word2Vec(len(words))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 负样本按词频抽取。0.75 次方是论文的经验值,让低频词也有机会
    noise = count.float() ** 0.75

    # 验证集只生成一次,这样每轮的验证损失可以直接比较
    valid_pairs = make_pairs(subsample(valid, count))
    valid_negatives = sample_negatives(noise, len(valid_pairs))

    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0
        segments = subsample(train, count).split(SEGMENT)  # 每轮重新丢词,再切成小段
        for i in torch.randperm(len(segments)).tolist():
            pairs = make_pairs(segments[i])                # [B, 2]
            loss = model(pairs[:, 0], pairs[:, 1], sample_negatives(noise, len(pairs)))
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证损失,只保存最好的模型
        with torch.no_grad():
            valid_loss = model(valid_pairs[:, 0], valid_pairs[:, 1], valid_negatives).item()
        print(f"第 {epoch} 轮  训练损失 {total_loss / len(segments):.4f}  "
              f"验证损失 {valid_loss:.4f}", flush=True)
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"训练完成,最好的模型(验证损失 {best_loss:.4f})已保存到 {MODEL_PATH}")


if __name__ == "__main__":
    main()
