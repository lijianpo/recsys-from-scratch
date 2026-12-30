# DPN(Dynamic Parameterized Network) 精排入门示例(PyTorch + MovieLens-1M)

动态参数网络:全连接层的权重不是固定的,而是根据每条样本自己算出来。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 dpn.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `DynamicLinear`。

## 核心思想

```
Embedding -> 特征级动态层 -> 普通全连接层 -> 动态全连接层 x 2 -> 喜欢的概率
    |                                            ^
    +---- 作为上下文 z,为每条样本生成权重 ------+
```

- **普通全连接层**:y = W x + b,所有样本共用同一个 W。
- **动态全连接层**:y = W(z) x + b(z)。准备 8 套权重,根据上下文 z 算出每套用多少,混合成这条样本的权重。
- W(z) x 里有 z 和 x 的乘积,所以能自然地学到特征交叉。论文还证明了 DCN 的交叉层是它的一种特例。

## 参考结果(CPU,训练 6 轮)

任务:预测是否喜欢(评分 >= 4),评分为 3 的样本算作不喜欢,随机按 8:1:1 切分。

| 模型 | 测试集 AUC |
| --- | --- |
| LR | 0.7822 |
| FM | 0.7963 |
| AutoInt | 0.8010 |
| DPN | 0.8046 |
| xDeepFM | 0.8047 |
| DCN | 0.8048 |
| DCN-V2 | 0.8059 |
| DeepFM | 0.8103 |
| FinalMLP | 0.8124 |
| KarSein(学习率 0.003) | 0.8177 |

各模型的数据、切分和训练轮数(6 轮)都相同,学习率除 KarSein 外都是 0.001。
每个只训练了一次,相差千分之几不能说明谁更强。

## 为了简单做的取舍

- 随机切分数据,每部电影只用第一个类型。
- 论文用两层网络直接生成权重,这里用 "混合 8 套权重" 的方式(论文也提到可以用多头来降低计算量)。
- 只实现了特征级(feature-based)的版本,没有实现序列版本。

## 论文

- [Dynamic Parameterized Network for CTR Prediction](https://arxiv.org/abs/2111.04983)
