# PLE(Progressive Layered Extraction) 精排入门示例(PyTorch + MovieLens-1M)

在 MMOE 的基础上增加任务专属的专家,减少任务之间的干扰。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 ple.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py` 中的 `ExtractionLayer`。

## 核心思想

```
特征 -> Embedding -> 提取层 1 -> 提取层 2 -> 每个任务一个塔 -> 预测

每个提取层:  任务 1 的专家    共享专家    任务 2 的专家
                  \          /      \          /
                  任务 1 的门控       任务 2 的门控
```

- MMOE 的专家全部共享,任务之间可能互相干扰。
- PLE 每个任务的门控只组合 "自己的专家 + 共享专家"。
- 提取层可以叠加多层,逐步把共享信息和专属信息分开。

## 参考结果(CPU)

| 模型 | like(评分 >= 4) | love(评分 == 5) |
| --- | --- | --- |
| MMOE | 0.7844 | 0.7948 |
| PLE | 0.7859 | 0.7956 |
| ESMM | 0.7833 | 0.7929 |

三个模型的数据、切分、训练轮数(5 轮)和学习率都相同。每个只训练了一次,差距很小,不能说明谁更强。

## 为了简单做的取舍

- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。
- `like` 和 `love` 都来自同一个评分,两个任务很相似,不容易体现 PLE 的优势。

## 论文

- [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236)

`doi.org` 链接会跳转到出版社网站,有的需要付费,可以用标题搜索免费版本。
