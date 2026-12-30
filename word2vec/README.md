# word2vec 入门示例(PyTorch + text8)

word2vec:从大量文本中给每个词学一个向量,意思相近的词向量也相近。

它本身不是推荐模型,但推荐中的 Item2Vec、DeepWalk、EGES 都直接用了它的训练方法,所以值得先学。

## 核心思想

**经常出现在相似上下文中的词,意思相近。** 于是让模型做一个小任务:用中间的词,猜它周围的词(Skip-gram)。

```
the  quick  [brown]  fox  jumps     窗口为 2 时,用 brown 分别猜 the、quick、fox、jumps
```

我们并不关心猜得准不准,只是借这个任务得到词向量。

三个关键技巧:

| 技巧 | 要解决的问题 | 做法 | 代码 |
| --- | --- | --- | --- |
| 负采样 | 在 3 万多个词中做 softmax 太慢 | 只判断 "这两个词是否真的相邻",每个真的配 5 个随机的 | `model.py` 的 `forward` |
| 高频词降采样 | the、of 到处都是,没有多少信息 | 越常见的词,越容易被随机丢掉 | `train.py` 的 `subsample` |
| 随机窗口 | 离得近的词关系更密切 | 窗口大小从 1~5 随机选,近的词被选中的机会更多 | `train.py` 的 `make_pairs` |

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 word2vec.pt
python test.py                      # 做词类比题,并展示最相似的词
```

语料放在上一级的公共目录 `../data/text8/`,不存在时会自动下载(约 30MB,原网站较慢,可能要几分钟以上)。

## 阅读顺序

1. `data.py`:把文本变成一长串词编号
2. `model.py`:重点看 `forward`,也就是负采样损失。它和 `Item2Vec/model.py` 几乎一样
3. `train.py`:重点看 `subsample` 和 `make_pairs`,正样本就是在这里产生的
4. `test.py`:重点看 `answer`,怎样用向量加减来做题

## 参考结果(CPU,训练 5 轮,约 9 分钟)

测试用原论文的词类比题:"man 对 king,相当于 woman 对谁?" 计算 `king - man + woman`,再找最近的词。
要从 31892 个词中恰好选中答案才算对,随机猜几乎是 0。对照方法不做加减,直接找和第三个词最相似的词。

| 题目类别 | 例子 | word2vec | 对照 |
| --- | --- | --- | --- |
| 国籍 | Australia : Australian | 0.5740 | 0.0000 |
| 家庭成员 | boy : girl | 0.4837 | 0.2288 |
| 常见国家的首都 | Athens : Greece | 0.3458 | 0.0000 |
| 比较级 | big : bigger | 0.3413 | 0.0571 |
| 反义词 | aware : unaware | 0.1601 | 0.2222 |
| **全部 14 类,12570 题** | | **0.2657** | 0.0887 |

总体上向量加减确实有用,但不是每一类都有用:反义词和现在分词两类还不如对照方法。

| 词 | 最相似的几个词 |
| --- | --- |
| computer | computers、computing、hardware |
| france | belgium、netherlands、spain |
| three | four、five、two |

例题:`paris - france + japan = tokyo`,`bigger - big + small = smaller` 都对了;
最有名的 `king - man + woman` 得到的是 isabella(一位女王的名字),而不是 queen。

## 验证损失低,不等于词向量好

学习率是按验证损失选的。但是把三个模型都拿去做题,会发现:

| 学习率 | 验证损失(越小越好) | 词类比正确率(越大越好) |
| --- | --- | --- |
| 0.001(选用) | **2.3811** | 0.2657 |
| 0.002 | 2.3887 | **0.3487** |
| 0.005 | 2.4295 | 0.3275 |

损失最低的,做题反而最差。损失衡量的是 "猜邻居",而我们真正想要的是 "好用的词向量",两者有关系但不是一回事。
推荐中也一样:损失下降了,线上效果不一定变好,所以要尽量用接近最终目标的指标来选模型。

这里没有因为测试成绩改用 0.002,因为**用测试集挑参数,测试成绩就不可信了**。
正确的做法是另外留出一部分类比题作为验证集,可以当作练习。每个学习率只训练了一次,差距中也有随机波动。

## 和 Item2Vec 的关系

| word2vec | Item2Vec |
| --- | --- |
| 一个词 | 一部电影 |
| 相距不超过 5 个词 | 同一个用户喜欢的任意两部电影 |
| 向量相近 = 意思相近 | 向量相近 = 喜欢的人相似 |

## 和论文的区别

- 论文还提出了 CBOW(用周围的词猜中间的词)和层次 softmax,这里只实现最常用的 Skip-gram + 负采样。
- 论文用十亿到几百亿个词训练,这里只有约 1700 万个,所以正确率低很多。
- 论文每次更新一对词并使用 SGD,这里每批约 1.2 万对并使用 Adam,在 PyTorch 中更快。
- 去掉了出现少于 20 次的词。类比题中有词不在词表里的也去掉了,所以是 12570 题,而不是全部 19544 题。

## 论文

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)(Skip-gram 和 CBOW)
- [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)(负采样和高频词降采样)
