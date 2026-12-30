# MMOE 入门示例(PyTorch + MovieLens-1M)

用一个模型同时预测两个任务:

- `like`:用户是否喜欢这部电影(评分 >= 4)
- `love`:用户是否非常喜欢这部电影(评分 == 5)

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入已装好依赖的公共虚拟环境
python train.py             # 训练,保存模型到 mmoe.pt
python test.py              # 在测试集上评估
```

换一台机器时,先执行 `pip install -r requirements.txt`。
数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。

## 阅读顺序

1. `data.py`:下载数据、处理特征、构造标签、切分数据集
2. `model.py`:MMOE 模型(重点看 `forward`)
3. `train.py`:训练循环和 AUC 评估
4. `test.py`:测试集评估,打印几条预测

## 模型结构

```
            特征 -> Embedding -> x
                       |
      +----------------+----------------+
      |                |                |
    门控 1       专家 1 ~ 专家 4       门控 2
      |            (共享)             |
      +--> 加权求和 <--+--> 加权求和 <--+
              |               |
             塔 1            塔 2
              |               |
             like            love
```

- **专家**:所有任务共享,各自从输入中提取信息。
- **门控**:每个任务一个,决定该任务更看重哪些专家。
- **塔**:每个任务一个,输出最终预测。

## 参考结果(CPU,训练 5 轮)

| 任务 | 测试集 AUC |
| --- | --- |
| like | 0.7844 |
| love | 0.7948 |

## 为了简单做的取舍

- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 一部电影有多个类型时,只用第一个。
- 两个任务的损失直接相加,没有调整权重。

## 论文

- [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts](https://doi.org/10.1145/3219819.3220007)

`doi.org` 链接会跳转到出版社网站,有的需要付费,可以用标题搜索免费版本。
