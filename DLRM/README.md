# DLRM 精排入门示例(PyTorch + MovieLens-1M)

Meta 开源的推荐模型,常作为工业界的基线和硬件性能测试的标准。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 dlrm.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
数值特征 -> 底部网络 -> 向量 --+
                               +--> 两两点积 --> 顶部网络 -> 喜欢的概率
类别特征 -> Embedding -> 向量 -+
```

- 数值特征(如年龄)先通过小网络变成向量,这样就能和类别特征的向量一起做点积。
- 顶部网络只看点积结果和数值特征的向量,不看原始 Embedding,所以比较省计算。
- 它的价值不在结构新颖,而在简单、容易扩展到超大的 Embedding 表。

## 参考结果(CPU)

| 模型 | 测试集 AUC |
| --- | --- |
| LR | 0.7822 |
| FM | 0.7963 |
| AFM | 0.7992 |
| AutoInt | 0.8010 |
| **DLRM** | **0.8017** |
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
| NFM | 0.8129 |
| MaskNet | 0.8135 |
| ClickPrompt(DCN-V2 + BERT 预训练) | 0.8168 |
| KarSein(学习率 0.003) | 0.8177 |
| PNN | 0.8177 |
| DHEN | 0.8178 |

各模型的数据、切分和训练轮数(6 轮)都相同,学习率除 KarSein 外都是 0.001。
只训练一次的结果有波动,相差千分之几不能说明谁更强,详见上一级 README 的 "随机波动有多大"。

## 为了简单做的取舍

- MovieLens 没有真正的数值特征,这里把有大小顺序的年龄段当作数值特征。
- 论文的重点之一是多机多卡并行训练,这里没有涉及。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Deep Learning Recommendation Model for Personalization and Recommendation Systems](https://arxiv.org/abs/1906.00091)
