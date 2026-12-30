# SIM(Search-based Interest Model) 精排入门示例(PyTorch + MovieLens-1M)

先从全部历史中检索,再做注意力,解决历史太长的问题。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 sim.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `SIM`。

## 核心思想

```
全部历史 --(检索同类型)--> 长期历史 --> 注意力 -> 长期兴趣 --+
最近历史 ----------------> 短期历史 --> 注意力 -> 短期兴趣 --+--> MLP -> 喜欢的概率
候选电影、用户特征 ------------------------------------------+
```

用户的历史可能有成千上万条,全部做注意力太慢。SIM 分两步:

1. **检索**:从全部历史中找出和候选电影同类型的 20 部,在 `data.py` 的 `build_history` 中。
   历史提前按 "用户 + 类型" 分好组,检索时直接取,所以很快。
2. **注意力**:只对检索结果做精细计算,做法和 DIN 相同。

## 参考结果(CPU)

| 模型 | 测试集 AUC |
| --- | --- |
| DIN | 0.7964 |
| SIM | 0.7979 |
| BST | 0.7988 |
| DIEN | 0.7993 |

各模型的数据、切分、训练轮数(5 轮)和学习率都相同。每个只训练了一次,
差距和换随机种子的波动差不多大,不能说明谁更强。
在 `DIN` 目录的对照实验中,只要使用了 `user_id`,历史序列在这份数据上就几乎没有帮助。
这里每个用户按时间切分数据,所以 AUC 不能和随机切分的项目(如 `DeepFM`)比较。

## 为了简单做的取舍

- 每部电影只用第一个类型。
- 只实现了按类型检索(硬检索)。论文还有按向量相似度检索的版本(软检索)。
- MovieLens 的历史不算长,只能演示做法,体现不出 SIM 的速度优势。

## 论文

- [Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction](https://arxiv.org/abs/2006.05639)
