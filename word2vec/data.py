"""第 1 步:读取并处理 text8 语料。

text8 是一段英文维基百科,共约 1700 万个词,只有小写字母和空格,没有标点,也不分句。

处理过程:
    文本 -> 去掉出现次数太少的词 -> 每个词换成编号 -> 最后 1% 作为验证集,其余作为训练集

测试不用这段文本,而是用原论文的 "词类比" 题,例如:Athens 对 Greece,相当于 Beijing 对 China。
"""
import os
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import torch

TEXT_URL = "https://mattmahoney.net/dc/text8.zip"
QUESTION_URL = "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"
# 公共数据目录 ../data,多个项目共用,不用重复下载
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MIN_COUNT = 20  # 出现次数少于 20 的词直接去掉,次数太少学不好


def download_file(url, path):
    """如果本地没有这个文件,就下载。"""
    if os.path.exists(path):
        return
    print(f"正在下载 {url} ...")
    # 先下载到临时文件,成功后再改名,避免中断后留下不完整的文件
    urllib.request.urlretrieve(url, f"{path}.tmp")
    os.rename(f"{path}.tmp", path)


def download():
    os.makedirs(f"{DATA_DIR}/text8", exist_ok=True)
    download_file(QUESTION_URL, f"{DATA_DIR}/text8/questions-words.txt")
    if not os.path.exists(f"{DATA_DIR}/text8/text8"):
        download_file(TEXT_URL, f"{DATA_DIR}/text8.zip")  # 约 30MB
        with zipfile.ZipFile(f"{DATA_DIR}/text8.zip") as f:
            f.extractall(f"{DATA_DIR}/text8")


def load_data():
    """返回训练文本、验证文本(都是词编号)、词表、每个词在训练文本中的次数。"""
    download()
    with open(f"{DATA_DIR}/text8/text8") as f:
        text = f.read().split()

    # 1. 词表:按出现次数从多到少排列,words[i] 就是编号为 i 的词
    words = [word for word, count in Counter(text).most_common() if count >= MIN_COUNT]
    word_id = {word: i for i, word in enumerate(words)}

    # 2. 把文本换成编号,不在词表中的词直接去掉
    ids = torch.tensor([word_id[word] for word in text if word in word_id])  # [文本长度]

    # 3. 切分:最后 1% 作为验证集
    num_train = int(len(ids) * 0.99)
    train, valid = ids[:num_train], ids[num_train:]
    count = torch.bincount(train, minlength=len(words))  # [词数]
    return train, valid, words, count


def load_questions(words):
    """读取词类比题。返回 {题目类别: [题数, 4]},每行是 (a, b, c, d) 四个词的编号。

    含义是 "a 对 b,相当于 c 对 d",模型要根据前三个词猜出 d。
    """
    word_id = {word: i for i, word in enumerate(words)}
    questions = {}
    with open(f"{DATA_DIR}/text8/questions-words.txt") as f:
        for line in f:
            parts = line.lower().split()
            if parts[0] == ":":                             # 例如 ": family",表示新的一类
                category = parts[1]
                questions[category] = []
            elif all(word in word_id for word in parts):    # 四个词都在词表中才能做
                questions[category].append([word_id[word] for word in parts])
    return {name: torch.tensor(rows) for name, rows in questions.items() if rows}


if __name__ == "__main__":
    train, valid, words, count = load_data()
    print("词数:", len(words), " 文本长度(训练/验证):", len(train), len(valid))
    print("最常见的 10 个词:", words[:10])
    print("训练文本开头:", " ".join(words[i] for i in train[:15].tolist()))
    questions = load_questions(words)
    print("词类比题数:", sum(len(rows) for rows in questions.values()))
    print("例题:", [words[i] for i in questions["family"][0].tolist()])
