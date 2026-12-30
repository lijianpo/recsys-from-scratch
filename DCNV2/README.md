# DCN-V2 精排入门示例(PyTorch + MovieLens-1M)

DCN 的改进版:把交叉层的权重从向量变成矩阵。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 dcnv2.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `CrossLayer`。

## 核心思想

```
                     +-> Cross 交叉层 x 3 --+
特征 -> Embedding ---+                      +--> 拼接 -> 喜欢的概率
                     +-> Deep 多层网络 -----+

DCN    的交叉层:新的 x = x0 * (x 和 w 的点积) + b + x     w 是向量
DCN-V2 的交叉层:新的 x = x0 * (W x + b) + x                W 是矩阵
```

- 建议和 `DCN/model.py` 对照着看,只有 `CrossLayer` 不同。

## 参考结果(CPU)

| 模型 | 测试集 AUC |
| --- | --- |
| LR | 0.7822 |
| FM | 0.7963 |
| AutoInt | 0.8010 |
| xDeepFM | 0.8047 |
| DCN | 0.8048 |
| DCN-V2 | 0.8059 |
| Wide & Deep(同样的初始化) | 0.8075 |
| DeepFM | 0.8103 |

各模型的数据、切分、训练轮数(6 轮)和学习率都相同。每个只训练了一次,
且训练结束时多数模型的验证 AUC 还在上升,所以相差千分之几不能说明谁更强。
`DeepWide` 目录中的 AUC 是 0.7939,因为它的 Embedding 初始值较大;改小后是 0.8075。

## 为了简单做的取舍

- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。
- 论文还提出把矩阵 W 拆成两个小矩阵来减少参数,这里没有实现。

## 论文

- [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535)
