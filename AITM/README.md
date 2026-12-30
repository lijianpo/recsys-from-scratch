# AITM 多任务精排入门示例(PyTorch + MovieLens-1M)

用户行为有先后顺序(点击 -> 购买),把前一步学到的信息传给后一步。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 aitm.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
Embedding -+-> 塔 1(点击)-> 点击的信息 ---------------------> 点击的概率
           |                      | 迁移
           +-> 塔 2(购买)-> 注意力融合(两份信息各占多少)--> 购买的概率
```

- 越往后样本越少,例如购买比点击少得多。前一步的信息可以帮助后一步。
- **顺序惩罚**:必须先点击才能购买,所以 P(购买) 不应该大于 P(点击)。预测违反时加上惩罚。
- 和 ESMM 的区别:ESMM 用概率相乘保证顺序,AITM 传递的是向量,信息更多,也更容易扩展到很多步。

这里用 like(评分 >= 4)模拟点击,love(评分 == 5)模拟购买。

## 参考结果(CPU)

| 任务 | 测试集 AUC |
| --- | --- |
| like | 0.8002 |
| love | 0.8107 |

预测中 P(love) > P(like) 的比例为 0,符合先后顺序。

`MMOE`、`PLE`、`ESMM` 目录的 Embedding 初始值较大(标准差 1,这里是 0.01),所以那边的 AUC 偏低,不能直接比较。

## 为了简单做的取舍

- 只有两步。论文是 "曝光 -> 点击 -> 申请 -> 通过 -> 激活" 的长链路,步骤越多优势越明显。
- 随机切分数据,每部电影只用第一个类型。

## 论文

- [Modeling the Sequential Dependence among Audience Multi-step Conversions with Multi-task Learning in Targeted Display Advertising](https://arxiv.org/abs/2105.08489)
