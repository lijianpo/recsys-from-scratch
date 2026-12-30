# FinalMLP 精排入门示例(PyTorch + MovieLens-1M)

两个普通的多层网络并联,加上门控和双线性融合,就能超过很多复杂的模型。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 finalmlp.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `FeatureGate` 和 `BilinearFusion`。

## 核心思想

```
             +-> 门控 1(看用户特征)-> 多层网络 1 -> o1 --+
Embedding ---+                                          +--> 双线性融合 -> 喜欢的概率
             +-> 门控 2(看电影特征)-> 多层网络 2 -> o2 --+
```

- **门控**:根据用户特征(或电影特征)给输入的每一维乘上 0~2 的权重。
  两个网络看到的输入不一样,才能学到不同的东西。
- **双线性融合**:分数 = w1·o1 + w2·o2 + o1·W·o2。最后一项让两个网络的输出互相相乘,
  普通的拼接或相加做不到这一点。为了减少参数,把向量切成 4 段分别计算(多头)。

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
- 门控网络只有一层隐藏层。

## 论文

- [FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction](https://arxiv.org/abs/2304.00902)
