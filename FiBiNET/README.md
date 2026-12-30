# FiBiNET 精排入门示例(PyTorch + MovieLens-1M)

先判断每个特征有多重要(SENet),再用双线性的方式做特征交叉。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 fibinet.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
             +-> 原始向量 ----------> 双线性交叉 --+
Embedding ---+                                     +--> 多层网络 --+
             +-> SENet 加权的向量 --> 双线性交叉 --+               +--> 相加 -> 喜欢的概率
特征 ------> 线性部分 ---------------------------------------------+
```

- **SENet** 分三步:压缩(每个特征的向量取平均,得到一个数)-> 激励(小网络算出每个特征的权重)-> 加权。
  它来自图像领域,可以很方便地加到别的模型里。
- **双线性交叉**:(v_i W) * v_j。点积是 "对应位置相乘再相加",双线性先用矩阵 W 变换一下,更灵活。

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
| **FiBiNET** | **0.8058** |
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

- 双线性的矩阵 W 每个特征一个(论文中的 Field-Each)。论文还有全部共用一个和每对特征一个的版本。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [FiBiNET: Combining Feature Importance and Bilinear feature Interaction for Click-Through Rate Prediction](https://arxiv.org/abs/1905.09433)
