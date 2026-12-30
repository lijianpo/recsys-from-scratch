# DIEN(Deep Interest Evolution Network) 精排入门示例(PyTorch + MovieLens-1M)

在 DIN 的基础上,学习用户兴趣随时间的变化。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 dien.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `AUGRU`。

## 核心思想

```
历史电影 -> GRU -> 每一步的兴趣 -> AUGRU -> 最终兴趣 --+
                                    ^                  |
候选电影 ---------------------------+------------------+--> MLP -> 喜欢的概率
用户特征 ----------------------------------------------+
```

- **GRU**:按时间顺序读历史,得到每一步的兴趣。
- **辅助损失**:让第 t 步的兴趣去预测第 t+1 步喜欢的电影,帮助 GRU 学得更好。
- **AUGRU**:带注意力的 GRU。和候选电影越相关的历史,对兴趣的更新越大。

GRU 要按时间一步一步算,不能并行,所以训练比 DIN 慢。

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
- 辅助损失用点积计算分数,论文用的是一个小网络。

## 论文

- [Deep Interest Evolution Network for Click-Through Rate Prediction](https://arxiv.org/abs/1809.03672)
