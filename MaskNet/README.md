# MaskNet 精排入门示例(PyTorch + MovieLens-1M)

根据每条样本生成一个 "掩码",放大重要的位置,缩小不重要的位置。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 masknet.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
             +-> MaskBlock 1 --+
Embedding ---+-> MaskBlock 2 --+--> 拼接 -> 多层网络 -> 喜欢的概率
             +-> MaskBlock 3 --+

MaskBlock:  掩码网络(整条样本)* 归一化的 Embedding -> 全连接 -> 归一化 -> ReLU
```

- 普通多层网络只做加法,掩码带来了乘法。
- 和 FiBiNET 的 SENet 相比:SENet 给每个特征一个权重,MaskNet 给向量的每一维一个权重,更细。
- 用 3 个并列的 MaskBlock,每个可以关注不同的方面。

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
| NFM | 0.8129 |
| **MaskNet** | **0.8135** |
| ClickPrompt(DCN-V2 + BERT 预训练) | 0.8168 |
| KarSein(学习率 0.003) | 0.8177 |
| PNN | 0.8177 |
| DHEN | 0.8178 |

各模型的数据、切分和训练轮数(6 轮)都相同,学习率除 KarSein 外都是 0.001。
只训练一次的结果有波动,相差千分之几不能说明谁更强,详见上一级 README 的 "随机波动有多大"。

## 为了简单做的取舍

- 只实现了并行版本,论文还有把 MaskBlock 一个接一个串起来的版本。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [MaskNet: Introducing Feature-Wise Multiplication to CTR Ranking Models by Instance-Guided Mask](https://arxiv.org/abs/2102.07619)
