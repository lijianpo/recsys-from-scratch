# AFN 精排入门示例(PyTorch + MovieLens-1M)

用对数和指数的技巧,让模型自己学习特征交叉的 "阶数"。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 afn.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
Embedding -> 取对数 -> 加权求和 -> 取指数 -> 多层网络 -> 喜欢的概率
```

关键公式:`exp(w1*ln(a) + w2*ln(b)) = a^w1 * b^w2`

- w1=1, w2=1 时是 a*b(二阶交叉);w1=2, w2=1 时是 a*a*b(三阶);w1=1, w2=0 时只用 a。
- 权重 w 是学出来的,所以 "谁和谁交叉、交叉几阶" 由模型决定,不用提前规定。
- 对数只能用于正数,所以先取绝对值,并限制最小为 0.0001。

## 参考结果(CPU)

| 模型 | 测试集 AUC |
| --- | --- |
| LR | 0.7822 |
| FM | 0.7963 |
| AFM | 0.7992 |
| AutoInt | 0.8010 |
| DLRM | 0.8017 |
| DPN | 0.8046 |
| GDCN | 0.8046 |
| xDeepFM | 0.8047 |
| DCN | 0.8048 |
| **AFN** | **0.8056** |
| FiBiNET | 0.8058 |
| DCNV2 | 0.8059 |
| FNN | 0.8089 |
| FFM | 0.8090 |
| EDCN | 0.8098 |
| DeepFM | 0.8103 |
| Wukong | 0.8122 |
| FinalMLP | 0.8124 |
| NFM | 0.8129 |
| MaskNet | 0.8135 |
| ClickPrompt(DCN-V2 + BERT 预训练) | 0.8168 |
| KarSein(学习率 0.003) | 0.8177 |
| PNN | 0.8177 |
| DHEN | 0.8178 |

各模型的数据、切分和训练轮数(6 轮)都相同,学习率除 KarSein 外都是 0.001。
只训练一次的结果有波动,相差千分之几不能说明谁更强,详见上一级 README 的 "随机波动有多大"。

## 为了简单做的取舍

- Embedding 从 1 附近开始(ln(1) = 0),比从 0 附近开始稳定。
- 32 个对数神经元,论文用得更多。
- 没有实现 AFN+(再并联一个多层网络)。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Adaptive Factorization Network: Learning Adaptive-Order Feature Interactions](https://arxiv.org/abs/1909.03276)
