# 统一对照实验

让 LR、FM、DeepFM 和 DCNV2 在相同的数据与训练条件下比较。

## 运行

在本目录执行以下命令。已安装[六阶段依赖](../README.md)时可以跳过第一行。

```bash
python -m pip install -r requirements.txt
python train.py
python test.py
```

## 自定义实验

```bash
python run.py --models LR FM DeepFM DCNV2 --split temporal --seeds 42 43 44 --epochs 3
```

[model.py](model.py) 直接引用四个原始模型。共享 [训练循环](../common/ranking.py) 使用 Adam、学习率 0.003、批大小 2048。每轮评估验证集 LogLoss，加载最优权重后才计算测试指标。可选 `--split random` 研究打乱时间的影响。

[run.py](run.py) 依次执行训练和测试。每次会覆盖本目录的 `result.pt` 和 `results.csv`。表中每个种子占一行，包含切分、轮数、模型、参数量、训练耗时和整个测试集的预热后推理耗时。只有一个种子时，样本标准差没有定义。

## 按时间切分的 CPU 参考结果

| 模型 | 平均 AUC | 样本标准差 | 平均 GAUC | 参数量 |
| --- | ---: | ---: | ---: | ---: |
| LR | 0.79066 | 0.00008 | 0.70892 | 9,972 |
| FM | 0.80032 | 0.00015 | 0.72359 | 169,508 |
| DeepFM | 0.80988 | 0.00087 | 0.73486 | 190,245 |
| DCNV2 | 0.80737 | 0.00160 | 0.72905 | 208,305 |

**试一试**　把轮数改为 6，观察不同模型的验证损失曲线。保留旧 CSV，比较收敛速度。

[回到六阶段路线和评估设定](../README.md)
