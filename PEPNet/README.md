# PEPNet 多场景多任务精排入门示例(PyTorch + MovieLens-1M)

用两个小门控网络实现个性化:一个管场景,一个管用户。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 pepnet.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
场景 ----------------> 门控(EPNet)-> 缩放 Embedding 的每一维
用户 id、电影 id ----> 门控(PPNet)-> 缩放每个任务塔中每一层的输出
```

- 门控的输出在 0~2 之间:大于 1 放大,小于 1 缩小,等于 1 不变。
- EPNet 解决多场景问题:同一个特征在不同场景下的重要性不同。
- PPNet 解决多任务问题:相当于每个用户的网络参数都不同。
- 门控的输入做了 `detach`,只使用 Embedding 的值而不修改它,避免干扰主网络。

**这里的场景是模拟的**:MovieLens 没有场景信息,我们按电影类型分成动作、喜剧、剧情、其他四个 "频道"。
这个信息在 `genre` 特征里已经有了,而且四个场景的数据量差不多,所以多场景模型的优势在这里很难体现。

## 参考结果(CPU)

| 模型 | like AUC | love AUC |
| --- | --- | --- |
| 普通多任务网络(底层共享,对照) | 0.8042 | 0.8141 |
| **PEPNet** | 0.8041 | 0.8132 |
| HiNet | 0.8092 | 0.8181 |
| M2M | 0.8083 | 0.8177 |

以上是 3 个随机种子的平均值,数据、训练轮数(5 轮)和 Embedding 初始化都相同。
like 的波动范围:对照 0.8040 ~ 0.8043,PEPNet 0.8024 ~ 0.8065。

各场景的效果(直接运行 train.py 和 test.py 的结果):

| 场景 | like AUC | love AUC |
| --- | --- | --- |
| 动作频道 | 0.8190 | 0.8347 |
| 喜剧频道 | 0.7938 | 0.8082 |
| 剧情频道 | 0.7881 | 0.7849 |
| 其他频道 | 0.8211 | 0.8288 |

## 为了简单做的取舍

- PPNet 只用了用户 id 和电影 id。论文还有作者 id,并且给它们单独的 Embedding。
- 随机切分数据,每部电影只用第一个类型。
- `MMOE`、`PLE`、`ESMM` 目录的 Embedding 初始值较大(标准差 1,这里是 0.01),所以那边的 AUC 偏低,不能直接比较。

## 论文

- [PEPNet: Parameter and Embedding Personalized Network for Infusing with Personalized Prior Information](https://arxiv.org/abs/2302.01115)
