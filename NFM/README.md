# NFM 精排入门示例(PyTorch + MovieLens-1M)

把 FM 的二阶交叉保留成一个向量,再送进多层网络。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 nfm.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
Embedding -> 两两相乘再相加(得到一个向量)-> 多层网络 --+
特征 ------> 线性部分 -----------------------------------+--> 相加 -> 喜欢的概率
```

- FM 把所有交叉加成一个数,到此为止。NFM 先不加到底,留下一个 16 维的向量继续学习。
- 和 Wide & Deep 的区别:多层网络的输入已经是交叉过的结果,不是简单的拼接,所以网络可以很浅。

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
| AFN | 0.8056 |
| FiBiNET | 0.8058 |
| DCNV2 | 0.8059 |
| FNN | 0.8089 |
| FFM | 0.8090 |
| EDCN | 0.8098 |
| DeepFM | 0.8103 |
| Wukong | 0.8122 |
| FinalMLP | 0.8124 |
| **NFM** | **0.8129** |
| MaskNet | 0.8135 |
| ClickPrompt(DCN-V2 + BERT 预训练) | 0.8168 |
| KarSein(学习率 0.003) | 0.8177 |
| PNN | 0.8177 |
| DHEN | 0.8178 |

各模型的数据、切分和训练轮数(6 轮)都相同,学习率除 KarSein 外都是 0.001。
只训练一次的结果有波动,相差千分之几不能说明谁更强,详见上一级 README 的 "随机波动有多大"。

## 为了简单做的取舍

- 只在交叉结果上做归一化,没有使用论文中的 dropout。
- 验证 AUC 在第 3 轮后开始下降,说明过拟合了;保存的是验证集上最好的那一轮。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Neural Factorization Machines for Sparse Predictive Analytics](https://arxiv.org/abs/1708.05027)
