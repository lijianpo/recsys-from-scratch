# FNN 精排入门示例(PyTorch + MovieLens-1M)

先训练一个 FM,再用它的参数初始化多层网络。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 先训练 FM(fm.pt),再训练 FNN(fnn.pt)
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
第一阶段:训练 FM -> 得到每个特征的权重 w 和向量 v
第二阶段:Embedding 的初始值 = [w, v] -> 多层网络 -> 喜欢的概率
```

- Embedding 的参数很多,从随机数开始学比较慢。FM 简单、学得快,可以提供一个好的起点。
- 这是 "预训练 + 微调" 在推荐中的早期例子。
- 缺点:要训练两次;后来的 DeepFM 让 FM 和多层网络一起训练,省掉了预训练。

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
| **FNN** | **0.8089** |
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

- FM 训练 3 轮,FNN 训练 6 轮。因为多了预训练,和其他模型比较时总训练量更大。
- 省略了论文中多层网络部分的逐层预训练。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Deep Learning over Multi-field Categorical Data: A Case Study on User Response Prediction](https://arxiv.org/abs/1601.02376)
