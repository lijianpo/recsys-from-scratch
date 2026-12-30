# GDCN 精排入门示例(PyTorch + MovieLens-1M)

给 DCN-V2 的交叉层加上门控,过滤没用的交叉。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 gdcn.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
DCN-V2:  新的 x = x0 * (W x + b) + x
GDCN  :  新的 x = x0 * (W x + b) * 门控 + x      门控 = sigmoid(Wg x + bg)
```

- 交叉层越多,组合越多,其中很多是噪声。
- 门控给每一维一个 0~1 的数:接近 0 的交叉被过滤,接近 1 的保留。
- 论文的主要卖点是:层数增加时效果不会像 DCN-V2 那样变差。

## 参考结果(CPU)

| 模型 | 测试集 AUC |
| --- | --- |
| LR | 0.7822 |
| FM | 0.7963 |
| AFM | 0.7992 |
| AutoInt | 0.8010 |
| DLRM | 0.8017 |
| DPN | 0.8046 |
| **GDCN** | **0.8046** |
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

**门控有用吗?** 和 DCN-V2 各用 3 个随机种子训练:

| 模型 | 平均 AUC | 范围 |
| --- | --- | --- |
| DCN-V2 | 0.8060 | 0.8051 ~ 0.8072 |
| GDCN | 0.8064 | 0.8050 ~ 0.8072 |

两者的范围重叠,平均值几乎相同:在这份数据和 3 层的设置下,看不出门控有帮助。

## 为了简单做的取舍

- 3 层交叉层,和 `DCNV2` 目录相同,方便比较。没有实现更深的网络,所以没有验证论文 "层数多时更稳定" 的说法。
- 没有实现论文中压缩 Embedding 长度的方法(FDO)。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Towards Deeper, Lighter and Interpretable Cross Network for CTR Prediction](https://arxiv.org/abs/2311.04635)
