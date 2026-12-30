# DHEN 精排入门示例(PyTorch + MovieLens-1M)

在每一层同时使用几种不同的特征交叉方法,再一层层叠起来。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 dhen.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
         +-> 交叉模块(DCN-V2)----+
输入 ----+-> 自注意力模块(AutoInt)+--> 相加 + 残差 -> 归一化 -> 下一层
         +-> 全连接模块 -----------+
```

- 没有一种交叉方法在所有数据上都最好,干脆一起用。
- 分层叠加后,第二层的自注意力可以处理第一层交叉模块的结果,组合出新的交叉方式。
- 代价是计算量大,Meta 的论文为此还专门设计了并行训练的方法。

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
| MaskNet | 0.8135 |
| ClickPrompt(DCN-V2 + BERT 预训练) | 0.8168 |
| KarSein(学习率 0.003) | 0.8177 |
| PNN | 0.8177 |
| **DHEN** | **0.8178** |

各模型的数据、切分和训练轮数(6 轮)都相同,学习率除 KarSein 外都是 0.001。
只训练一次的结果有波动,相差千分之几不能说明谁更强,详见上一级 README 的 "随机波动有多大"。

## 为了简单做的取舍

- 2 层、3 种模块。论文的层数和模块种类更多。
- 模块的结果直接相加,论文还试了拼接和加权求和。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [DHEN: A Deep and Hierarchical Ensemble Network for Large-Scale Click-Through Rate Prediction](https://arxiv.org/abs/2203.11014)
