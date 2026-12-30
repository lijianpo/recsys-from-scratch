# Item2Vec 召回入门示例(PyTorch + MovieLens-1M)

Item2Vec:把 word2vec 用在推荐上,给每部电影学一个向量,相似的电影向量也相近。

## 核心思想

| word2vec | Item2Vec |
| --- | --- |
| 一句话 | 一个用户喜欢的所有电影 |
| 一个词 | 一部电影 |
| 常出现在同一句话里的词,意思相近 | 常被同一个人喜欢的电影,比较相似 |

模型只有两张向量表,没有网络层,也不需要用户特征和电影类型。它是学习召回最简单的起点。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 item2vec.pt
python test.py                      # 在测试集上评估,并展示最相似的电影
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。

## 阅读顺序

1. `data.py`:和 DSSM 相同,Item2Vec 只用到 "谁喜欢了哪部电影"
2. `model.py`:重点看 `forward`,也就是负采样损失
3. `train.py`:重点看 `sample_partners`(怎样配对)和 `score_all`(怎样用电影向量做推荐)
4. `test.py`:测试集评估、相似电影、一个用户的召回结果

## 训练和推荐

- **正样本**:同一个用户喜欢的两部电影。
- **负样本**:按热度随机抽 10 部电影。
- **推荐**:把用户最近喜欢的 5 部电影的向量加起来当作用户向量,再找最相似的电影。

## 参考结果(CPU,训练 20 轮,约 1 分半)

Recall@K:有多少比例的用户,他下一部喜欢的电影出现在召回的前 K 部里。

| 测试集 | Item2Vec | DSSM | 热门推荐 |
| --- | --- | --- | --- |
| Recall@10 | 0.0989 | 0.0609 | 0.0407 |
| Recall@50 | 0.2837 | 0.1943 | 0.1390 |
| Recall@100 | 0.4023 | 0.3071 | 0.2370 |

模型这么简单,却超过了 DSSM,主要是因为推荐时用了**最近的历史**,而这里的 DSSM 只用 `user_id`。

学到的相似电影(模型没有见过片名和类型):

| 电影 | 最相似的几部 |
| --- | --- |
| Toy Story | Toy Story 2、Aladdin、Groundhog Day |
| Star Wars IV | Raiders of the Lost Ark、The Terminator、Star Wars VI |
| Scream | Wes Craven's New Nightmare、The Craft、Scream 2 |

冷门电影的向量不太可靠,因为出现的次数太少,偶尔会混进不相关的结果。

学习率(0.003)和 "最近 5 部" 都是在验证集上选的。用最近 10 部时,测试 Recall@50 是 0.2710。

## 和论文的区别

- 论文会随机丢掉一部分热门商品,这里没有。
- 论文使用同一个集合中的所有配对,这里每轮为每条记录随机抽一个搭档,更简单也更快。
- 论文只用向量找相似商品,"用最近 5 部代表用户" 是这里为了做召回加上的。

## 论文

- [Item2Vec: Neural Item Embedding for Collaborative Filtering](https://arxiv.org/abs/1603.04259)
