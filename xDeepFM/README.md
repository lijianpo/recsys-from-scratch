# xDeepFM 精排入门示例(PyTorch + MovieLens-1M)

用 CIN(压缩交叉网络)以 "整个向量" 为单位做高阶交叉。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 xdeepfm.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `CIN`。

## 核心思想

```
         +-> 线性部分  -> 分数 1 --+
特征 ----+-> CIN       -> 分数 2 --+--> 相加 -> sigmoid -> 喜欢的概率
         +-> Deep      -> 分数 3 --+
```

CIN 的每一层做三件事:

1. 上一层的向量和最初的特征向量两两交叉(对应位置相乘)
2. 把得到的很多向量压缩成 16 个
3. 每个向量求和变成一个数,用来算分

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

## 论文

- [xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems](https://arxiv.org/abs/1803.05170)
