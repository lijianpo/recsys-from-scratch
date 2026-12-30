# Rocket Launching(火箭发射)入门示例(PyTorch + MovieLens-1M)

训练时让大网络陪着小网络一起学,上线时扔掉大网络。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练两次作对比
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
                      +-> 轻网络(火箭)  -> 分数 --+
共享的 Embedding -----+                             +--> 提示损失:轻网络模仿助推网络
                      +-> 助推网络      -> 分数 --+
```

- 像火箭发射:助推器把火箭送上去后就脱离,线上只留下又小又快的轻网络。
- **共享 Embedding**:助推网络帮忙把 Embedding 学得更好。
- **提示损失**:轻网络的分数要接近助推网络。对助推网络使用 `detach`,避免它被轻网络拖累。
- 和一般蒸馏的区别:不需要先训练好老师再训练学生,一次完成。

## 参考结果(CPU)

| 模型 | 3 个随机种子的平均 AUC | 范围 |
| --- | --- | --- |
| 轻网络(自己学) | 0.7932 | 0.7930 ~ 0.7935 |
| 轻网络(和助推网络一起学) | 0.7993 | 0.7982 ~ 0.7999 |
| 助推网络(线上不用) | 0.8021 | 0.8015 ~ 0.8024 |

3 个种子中,有助推网络时每次都更好。
去掉 Embedding 后,轻网络只有 1569 个参数,助推网络有 66049 个,小了约 42 倍。

## 为了简单做的取舍

- 只共享 Embedding,论文还共享了底部的几层网络。
- 随机切分数据,每部电影只用第一个类型。

## 论文

- [Rocket Launching: A Universal and Efficient Framework for Training Well-performing Light Net](https://arxiv.org/abs/1708.04106)
