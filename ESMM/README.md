# ESMM(Entire Space Multi-Task Model) 精排入门示例(PyTorch + MovieLens-1M)

利用 "曝光 -> 点击 -> 购买" 的关系,更好地预测转化率。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 esmm.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `ESMM`。

## 核心思想

```
                     +-> CTR 塔 -> P(点击)          --+
特征 -> Embedding ---+                                +--> 相乘 -> P(点击且购买)
                     +-> CVR 塔 -> P(购买 | 已点击) --+
```

购买只发生在点击之后。只用点击过的样本训练 CVR 模型有两个问题:
样本太少;线上却要给所有曝光的商品打分,和训练时见过的不一致。

ESMM 的办法是利用公式 `P(点击且购买) = P(点击) x P(购买 | 已点击)`:
等号左边和 P(点击) 都能用全部曝光样本训练,CVR 塔就间接学到了。

MovieLens 没有点击和购买,这里用评分模拟:评分 >= 4 当作点击(like),评分 == 5 当作购买(love)。

## 参考结果(CPU)

| 模型 | like(评分 >= 4) | love(评分 == 5) |
| --- | --- | --- |
| MMOE | 0.7844 | 0.7948 |
| PLE | 0.7859 | 0.7956 |
| ESMM | 0.7833 | 0.7929 |

三个模型的数据、切分、训练轮数(5 轮)和学习率都相同。每个只训练了一次,差距很小,不能说明谁更强。

ESMM 的 love 一列就是 P(点击且购买) 的 AUC。
另外,CVR(只在点击过的样本上评估)的测试集 AUC 是 0.7090。

## 为了简单做的取舍

- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。
- 点击和购买是用评分模拟的,只能演示做法。想看真实效果,可以用 Ali-CCP 数据集。

## 论文

- [Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate](https://arxiv.org/abs/1804.07931)
