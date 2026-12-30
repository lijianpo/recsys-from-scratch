# LightGCN 召回入门示例(PyTorch + MovieLens-1M)

LightGCN:NGCF 的简化版,是图召回中最常用的基线。

## 核心思想

用户和电影组成一张图,喜欢就连一条边。每个节点不断吸收邻居的信息:

- 第 1 层:用户得到 "我喜欢哪些电影"
- 第 2 层:用户得到 "和我口味相似的人" 的信息
- 第 3 层:用户得到 "相似的人还喜欢什么"

NGCF 每层都有参数矩阵和激活函数。LightGCN 的作者发现,这些在协同过滤中没有帮助,
去掉之后每层只剩 "邻居加权求和",最后各层取平均。唯一的参数就是每个节点最初的向量。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 lightgcn.pt
python test.py                      # 在测试集上评估,并展示一个用户的召回结果
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。

## 阅读顺序

1. `data.py`:和 DSSM 相同
2. `model.py`:先看 `build_graph` 怎样建图,再看 `forward`,核心只有一行
3. `train.py`:BPR 损失
4. `test.py`:测试集评估,并和热门推荐对比

## 参考结果

Recall@K:有多少比例的用户,他下一部喜欢的电影出现在召回的前 K 部里。

| 测试集 | LightGCN | NGCF | BPR | 热门推荐 |
| --- | --- | --- | --- | --- |
| Recall@10 | 0.0611 | 0.0656 | 0.0537 | 0.0407 |
| Recall@50 | 0.2140 | 0.2266 | 0.1944 | 0.1390 |
| Recall@100 | 0.3263 | 0.3526 | 0.3029 | 0.2370 |

数据切分和其他召回模型相同,可以直接比较。

- LightGCN 比没有图的 BPR 好,说明传播确实有用。
- 这里 LightGCN 没有超过 NGCF,和论文的结论不同。论文训练 1000 轮,这里只有 20 轮:
  LightGCN 没有参数矩阵,收敛更慢。所以**不能据此说 NGCF 更好**。

## 和论文的区别

- 论文训练 1000 轮,这里为了在 CPU 上几分钟跑完,只训练 20 轮。
- 论文的学习率是 0.001,这里轮数少,用验证集选了 0.02。

## 论文

- [LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation](https://arxiv.org/abs/2002.02126)
