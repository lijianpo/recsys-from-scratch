# GRU4Rec 召回入门示例(PyTorch + MovieLens-1M)

GRU4Rec:最早用循环神经网络做推荐的模型之一。

## 核心思想

`最近 20 部电影 -> GRU 按顺序读一遍 -> 最后的状态 = 用户向量`

GRU 像一个人按顺序看记录:每看一部就更新一次记忆,由 "门" 决定忘掉多少旧的、记住多少新的。
所以它既知道用户看过什么,也知道先后顺序。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 gru4rec.pt
python test.py                      # 在测试集上评估,并展示一个用户的召回结果
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。

## 阅读顺序

1. `data.py`:重点看 `build_history`,历史最右边是最近的一部
2. `model.py`:重点看 `user_vector`
3. `train.py`:负采样 + softmax 损失,和 YoutubeDNN 相同
4. `test.py`:测试集评估,并和热门推荐对比

## 参考结果

Recall@K:有多少比例的用户,他下一部喜欢的电影出现在召回的前 K 部里。

| 测试集 | GRU4Rec | SDM | YoutubeDNN | 热门推荐 |
| --- | --- | --- | --- | --- |
| Recall@10 | 0.2423 | 0.2352 | 0.1121 | 0.0407 |
| Recall@50 | 0.4914 | 0.4947 | 0.3188 | 0.1388 |
| Recall@100 | 0.6110 | 0.6159 | 0.4487 | 0.2375 |

数据切分和其他召回模型相同,可以直接比较。

YoutubeDNN 对历史取平均,GRU4Rec 按顺序读,其他部分几乎一样,结果相差很大,说明顺序非常重要。
GRU4Rec 比更复杂的 SDM 结构简单,效果却差不多。

MovieLens 的用户常常一口气评很多电影,放大了顺序的作用,真实系统中的差距不会这么大(见 `SDM` 的分析)。

## 和论文的区别

- 论文针对没有登录的用户,只使用一次访问(会话)内的点击;这里使用用户最近的 20 部。
- 论文用 BPR 和 TOP1 损失,这里用 softmax,和其他召回模型一致。
- 论文把同一批次中其他会话的商品当负样本,这里随机抽取。

## 论文

- [Session-based Recommendations with Recurrent Neural Networks](https://arxiv.org/abs/1511.06939)
