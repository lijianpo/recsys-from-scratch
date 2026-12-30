# BST(Behavior Sequence Transformer) 精排入门示例(PyTorch + MovieLens-1M)

用 Transformer 处理用户行为序列。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 bst.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `BST`。

## 核心思想

```
[候选电影, 历史电影 1, ..., 历史电影 20] + 位置向量
                  |
             Transformer
                  |
       候选电影位置的输出 --+
用户特征 -------------------+--> MLP -> 喜欢的概率
```

- 把候选电影和历史电影放进同一个序列,让它们互相 "看"。
- DIN 只计算候选和历史的关系;BST 还能学到历史电影之间的关系和先后顺序。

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
- 只使用候选电影位置的输出。论文是把所有位置的输出拼接起来。
- 位置用序号表示。论文用的是行为距离现在的时间。

## 论文

- [Behavior Sequence Transformer for E-commerce Recommendation in Alibaba](https://arxiv.org/abs/1905.06874)
