# KarSein 精排入门示例(PyTorch + MovieLens-1M)

用 "可以学习的激活函数" 做特征交叉,来自 KAN 网络。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 karsein.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `LearnableActivation` 和 `KarSeinLayer`。

## 核心思想

```
             +-> 显式部分:以整个向量为单位交叉(两层)--+
Embedding ---+                                         +--> 相加 -> 喜欢的概率
             +-> 隐式部分:以单个数字为单位交叉(两层)--+
```

- **普通网络**:激活函数固定(如 ReLU),只学习权重。
- **KAN**:激活函数的形状也是学出来的。
- **KarSein 的每一层**:
  1. 两两相乘:和最初的特征向量相乘,补上 KAN 不擅长的乘法
  2. 可学习的激活函数:每个特征一条折线,学习折线上各点的高度
  3. 线性组合:把激活后的结果加权求和,再加上 SiLU 激活的一路(类似残差连接)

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
- 激活函数用一次 B 样条(折线),论文还用了更高次的曲线。
- 没有实现论文中让网络变稀疏的 L1 正则和熵正则。
- 学习率 0.001 时 4 轮后验证 AUC 停在 0.79,所以改用 0.003。

## 论文

- [Beyond KAN: Introducing KarSein for Adaptive High-Order Feature Interaction Modeling in CTR Prediction](https://arxiv.org/abs/2408.08713)
