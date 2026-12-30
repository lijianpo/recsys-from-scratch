# DeepWalk 召回入门示例(PyTorch + MovieLens-1M)

DeepWalk:在电影关系图上随机游走,再用 word2vec 学习电影向量。

## 核心思想

1. **建图**:同一个用户先后喜欢的两部电影之间连一条边。
2. **随机游走**:从每部电影出发,沿着边随机走,得到很多条路径。
3. **学习向量**:把路径当成句子,用 word2vec 训练,同一条路径上相近的电影向量也相近。

和 `Item2Vec` 的区别:Item2Vec 的句子是真实用户的历史;DeepWalk 的句子是走出来的,
可以把不同用户的行为串起来,发现间接相关的电影。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 deepwalk.pt
python test.py                      # 在测试集上评估,并展示最相似的电影
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。

## 阅读顺序

1. `data.py`:和 DSSM 相同
2. `model.py`:和 Item2Vec 完全相同
3. `train.py`:重点看 `build_edges`、`random_walks`、`make_pairs`
4. `test.py`:测试集评估、相似电影、一个用户的召回结果

## 参考结果

Recall@K:有多少比例的用户,他下一部喜欢的电影出现在召回的前 K 部里。

| 测试集 | DeepWalk | Item2Vec | 热门推荐 |
| --- | --- | --- | --- |
| Recall@10 | 0.1211 | 0.0989 | 0.0407 |
| Recall@50 | 0.3135 | 0.2837 | 0.1390 |
| Recall@100 | 0.4230 | 0.4023 | 0.2370 |

数据切分和其他召回模型相同,可以直接比较。

推荐时把用户最近喜欢的 3 部电影的向量加起来当作用户向量。这个数字很关键,是在验证集上选的:
用最近 10 部时,验证 Recall@50 只有 0.2510,3 部时是 0.3257。

## 和论文的区别

- 论文研究的是社交网络中的节点分类,这里用在电影推荐上。
- 论文用分层 softmax 加速,这里用负采样,更容易理解。
- 论文的图没有权重,这里有很多人连续看过的两部电影之间有多条边,更容易走到。

## 论文

- [DeepWalk: Online Learning of Social Representations](https://arxiv.org/abs/1403.6652)
