# recsys-from-scratch:从零实现推荐系统模型

这里有 **85 个基础模型与专题**，以及 [六阶段实战的 20 个练习](stages/README.md)。主要用 PyTorch 和 MovieLens-1M，中文讲解，CPU 可运行。词向量使用英文文本，在线实验使用模拟反馈。

- 初学推荐算法可以从下方的 [8 个基础模型](#第一步先学这-8-个) 开始。
- 想看模型怎样配合，可以直接读 [完整推荐链路](stages/RecSysPipeline/) 或启动 [选片室](stages/Demo/)。前 85 个项目仍然可以按原来的方式单独运行。

## 快速体验完整推荐

在仓库根目录激活 Python 环境后执行。首次启动会在本机训练所需的模型，以后复用权重。

```bash
python -m pip install -r stages/requirements.txt
python stages/Demo/run.py
```

打开 [本地页面](http://127.0.0.1:8000/)，选择喜欢的电影，比较四路召回和重排前后的结果。用 `python stages/run.py` 查看各阶段的项目，用 `python stages/run.py --stage 1` 训练并评估第一阶段。

| 阶段 | 实践问题 | 项目 |
| --- | --- | --- |
| 1 | 实验结果能否公平比较？ | [指标](stages/Metrics/) · [统一对照](stages/Benchmark/) · [负采样](stages/NegativeSampling/) · [多路召回](stages/MultiRecall/) |
| 2 | 新用户、统计特征、多个目标和小模型怎么处理？ | [冷启动](stages/ColdStart/) · [特征工程](stages/FeatureEngineering/) · [多目标融合](stages/MultiObjective/) · [知识蒸馏](stages/Distillation/) |
| 3 | 哪一步漏掉了用户喜欢的电影？ | [向量检索](stages/FaissRecall/) · [粗排](stages/CoarseRanking/) · [完整链路](stages/RecSysPipeline/) |
| 4 | 怎么判断推荐策略有效？ | [探索与利用](stages/ExploreExploit/) · [A/B 实验](stages/ABTest/) · [曝光偏差](stages/SampleBias/) |
| 5 | 模型能否直接生成电影编号？ | [VQ-VAE](stages/VQVAE/) · [RQ-VAE](stages/RQVAE/) · [TIGER](stages/TIGER/) · [HSTU](stages/HSTU/) |
| 6 | 如何实时查看每次推荐的依据？ | [FastAPI 服务](stages/ModelServing/) · [交互演示](stages/Demo/) |

## 安装

需要 Python 3(在 3.11 上测试过),不需要 GPU。所有项目共用一个虚拟环境,只用装一次:

```bash
python3 -m venv ~/venvs/torch       # 创建虚拟环境,各目录的 README 都使用这个路径
source ~/venvs/torch/bin/activate
pip install torch pandas scikit-learn lightgbm transformers
```

`lightgbm` 只有 GBDT_LR 用到,`transformers` 只有 ClickPrompt 用到,不学这两个可以不装。

**数据不在仓库里**,第一次运行时会自动下载到 `data/`。只有 ClickPrompt 用到的 BERT-tiny 需要手动下载,在仓库根目录运行:

```bash
mkdir -p data/bert-tiny
for f in config.json vocab.txt pytorch_model.bin; do
    curl -fL -o data/bert-tiny/$f https://huggingface.co/prajjwal1/bert-tiny/resolve/main/$f
done
```

如果自动下载失败(例如需要通过代理上网),可以自己下载 [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip),
放到 `data/ml-1m.zip`,程序会自动解压。word2vec 的语料同理,把 [text8.zip](https://mattmahoney.net/dc/text8.zip) 放到 `data/text8.zip`,
把 [questions-words.txt](https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt) 放到 `data/text8/questions-words.txt`。

训练好的模型也不在仓库里,所以要先运行 `train.py`,再运行 `test.py`。

## 怎么运行

```bash
source ~/venvs/torch/bin/activate   # 所有项目共用的虚拟环境
cd DeepFM                           # 进入任意一个目录
python train.py                     # 训练
python test.py                      # 测试
```

基础模型采用相同的目录结构，建议按这个顺序阅读。

| 文件 | 内容 |
| --- | --- |
| `data.py` | 读取和处理数据,直接运行可以看到样例 |
| `model.py` | 模型结构,**最值得看的文件** |
| `train.py` | 训练,保存验证集上最好的模型 |
| `test.py` | 在测试集上评估 |
| `README.md` | 核心思想、结果、和论文的区别 |

重排的目录多一个 `ranker.py`,是提供初始分数的简单精排模型。

六阶段练习复用 [公共数据和训练函数](stages/common/)，各自的 README 说明了阅读顺序和实验设定。

数据集在 `data/` 目录,所有项目共用。训练只用 CPU,大多数模型几分钟内完成;
较慢的是 MIMN、TransAct、GRU4Rec、TDM、SDM、ComiRec、SASRec、BERT4Rec、GLocalK、ClickPrompt 和 word2vec。

## 先了解:一次推荐的过程

```
全部电影(几千部) --召回--> 几百部 --精排--> 按分数排好序 --重排--> 调整顺序 --> 展示给用户
```

- **召回**:从海量内容中快速挑出候选。要快,可以粗略一些。
- **精排**:给每个候选仔细打分。要准,可以慢一些。这里的大部分模型都是精排模型,召回模型在 [第五部分](#五召回和序列推荐)。
- **重排**:精排一次只看一部电影,重排要看整个列表,例如避免连续出现相似的电影。在 [第六部分](#六重排)。

## 学习建议

### 第一步:先学这 8 个

85 个不用全看。按下面的顺序学,每个只比前面多一个新想法:

| 顺序 | 模型 | 重点看什么 | 论文 |
| --- | --- | --- | --- |
| 1 | [LR](LR/) | 打分模型的基本流程:特征 -> 分数 -> 概率 -> 损失 | [论文](https://doi.org/10.1145/1242572.1242643 "Predicting clicks: estimating the click-through rate for new ads") |
| 2 | [FM](FM/) | 什么是 Embedding,为什么点积能表示两个特征的组合 | [论文](https://doi.org/10.1109/ICDM.2010.127 "Factorization Machines") |
| 3 | [DeepFM](DeepFM/) | 怎样把 FM 和多层网络合在一起训练 | [论文](https://arxiv.org/abs/1703.04247 "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction") |
| 4 | [DCNV2](DCNV2/) | 专门设计的交叉层,每多一层,交叉的阶数加 1 | [论文](https://arxiv.org/abs/2008.13535 "DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems") |
| 5 | [DIN](DIN/) | 怎样用注意力从用户历史中提取兴趣 | [论文](https://arxiv.org/abs/1706.06978 "Deep Interest Network for Click-Through Rate Prediction") |
| 6 | [MMOE](MMOE/) | 一个模型怎样同时预测多个目标 | [论文](https://doi.org/10.1145/3219819.3220007 "Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts") |
| 7 | [DSSM](DSSM/) | 召回和精排的区别,为什么召回要用双塔 | [论文](https://doi.org/10.1145/2505515.2505665 "Learning deep structured semantic models for web search using clickthrough data") |
| 8 | [SASRec](SASRec/) | 怎样用 Transformer 预测下一个行为 | [论文](https://arxiv.org/abs/1808.09781 "Self-Attentive Sequential Recommendation") |

### 第二步:每个模型这样学

1. 看目录里的 `README.md`,弄清楚它要解决什么问题。
2. 运行 `python data.py`,看看模型的输入长什么样。
3. 读 `model.py` 的 `forward`,对照注释中的张量形状,自己在纸上画一遍数据的流动。
4. 运行 `train.py` 和 `test.py`。
5. 再读论文。先看摘要、引言和模型结构图,实验部分可以最后看。

### 第三步:动手改一改

改代码比只看代码学得快。下面几个练习都很小:

| 练习 | 怎么改 | 观察什么 |
| --- | --- | --- |
| FM 部分有多大用 | `DeepFM/model.py` 的 `forward` 中去掉 `self.linear(x)` 和 `fm_interaction(v)`,只留 `deep.squeeze(1)` | 就变成了普通多层网络。我们测得 AUC 从约 0.809 降到约 0.804 |
| 初始化有多重要 | `MMOE/model.py` 的 `__init__` 中,在创建 `self.embeddings` 之后加一行:`for table in self.embeddings: nn.init.normal_(table.weight, std=0.01)` | 我们测得 like AUC 从约 0.784 升到约 0.802 |
| 过拟合是什么样 | 不用改,直接运行 `NFM/train.py` | 训练损失一直下降,验证 AUC 却在第 3 轮达到 0.808 后降到 0.802 |
| 随机波动有多大 | 把 `train.py` 的 `torch.manual_seed(42)` 换成别的数字 | 同一个模型,结果也会差千分之几 |

每次只改一个地方,才知道变化是谁带来的。

### 第四步:按兴趣深入

| 方向 | 建议路线 |
| --- | --- |
| 特征交叉 | PNN -> DCNV2 -> FiBiNET -> FinalMLP -> DHEN |
| 用户行为序列 | DIN -> DIEN -> BST -> SIM -> ETA -> TWIN |
| 多任务和多场景 | MMOE -> PLE -> ESMM -> STAR -> PEPNet |
| 真实系统中的问题 | Calibration -> PositionBias -> PFD |
| 召回:先学这条 | ItemCF -> Item2Vec -> DSSM -> TwoTower -> YoutubeDNN -> GRU4Rec -> SDM |
| 召回:多兴趣 | MIND -> ComiRec |
| 召回:图 | DeepWalk -> EGES -> NGCF -> LightGCN -> PinSage |
| 序列推荐 | SASRec -> BERT4Rec |
| 重排 | MMR -> DPP -> SSD -> PRM -> Seq2Slate -> GeneratorEvaluator |

准备找工作或做实际项目时,"真实系统中的问题" 这条路线值得优先看,它和用哪种模型无关,几乎都会遇到。

### 容易踩的坑

- **不要只看 AUC 排名选模型**。相差千分之几多半是随机波动,见 [怎样看待这些结果](#怎样看待这些结果)。
- **小心标签泄漏**。如果 AUC 突然高得离谱,先检查特征里是不是藏了答案。例子见 [GBDT_LR](GBDT_LR/) 的统计特征。
- **比较之前先看设定**。数据切分、标签定义不同,AUC 就不能比较。

### 关于论文链接

- 把鼠标放在链接上可以看到论文标题。
- arXiv 的论文可以免费下载;`doi.org` 开头的会跳转到出版社网站,有的需要付费或通过学校访问,可以用标题搜索免费版本。
- 表中的年份是正式发表或首次公开的年份,和 arXiv 上的日期可能相差一年。
- LR 没有对应的 "原始论文",这里给的是早期用 LR 预测广告点击率的论文。`NN` 是自己设计的练习,没有论文。

---

## 一、特征交叉类精排模型

任务:预测用户是否喜欢一部电影(评分 >= 4),指标是 AUC(越大越好,0.5 相当于随机猜)。
它们的主要区别是:**怎样组合特征**(例如 "年轻人 x 动画片")。

### 1. 从线性模型到 FM

| 模型 | 年份 | 要解决的问题 | 做法 | 测试 AUC | 论文 |
| --- | --- | --- | --- | --- | --- |
| [LR](LR/) | — | 最简单的打分模型,一切的起点 | 每个特征取值一个权重,加起来 | 0.7822 | [论文](https://doi.org/10.1145/1242572.1242643 "Predicting clicks: estimating the click-through rate for new ads") |
| [GBDT_LR](GBDT_LR/) | 2014 | LR 不会组合特征,要靠人工设计 | 用树模型自动找组合,叶子编号交给 LR | 0.7978(多用了统计特征) | [论文](https://doi.org/10.1145/2648584.2648589 "Practical Lessons from Predicting Clicks on Ads at Facebook") |
| [FM](FM/) | 2010 | 人工交叉特征太多,很多组合没见过 | 每个特征一个向量,两两点积表示组合 | 0.7963 | [论文](https://doi.org/10.1109/ICDM.2010.127 "Factorization Machines") |
| [FFM](FFM/) | 2016 | FM 中一个向量要应付所有交叉 | 和不同种类的特征交叉时,使用不同的向量 | 0.8090 | [论文](https://doi.org/10.1145/2959100.2959134 "Field-aware Factorization Machines for CTR Prediction") |
| [AFM](AFM/) | 2017 | FM 认为所有交叉一样重要 | 用注意力给每一对交叉打权重 | 0.7992 | [论文](https://arxiv.org/abs/1708.04617 "Attentional Factorization Machines: Learning the Weight of Feature Interactions via Attention Networks") |

### 2. 加上多层网络

| 模型 | 年份 | 要解决的问题 | 做法 | 测试 AUC | 论文 |
| --- | --- | --- | --- | --- | --- |
| [FNN](FNN/) | 2016 | Embedding 从随机数开始学很慢 | 先训练 FM,用它的参数初始化多层网络 | 0.8089 | [论文](https://arxiv.org/abs/1601.02376 "Deep Learning over Multi-field Categorical Data: A Case Study on User Response Prediction") |
| [PNN](PNN/) | 2016 | 多层网络很难学会乘法 | 在 Embedding 后加一层内积和外积 | 0.8177 | [论文](https://arxiv.org/abs/1611.00144 "Product-based Neural Networks for User Response Prediction") |
| [DeepWide](DeepWide/) | 2016 | 只靠记忆推荐太死板,只靠泛化不够准 | Wide(线性,负责记忆)+ Deep(多层网络,负责泛化) | 0.7939(初始值较大;改小后 0.8075) | [论文](https://arxiv.org/abs/1606.07792 "Wide & Deep Learning for Recommender Systems") |
| [NFM](NFM/) | 2017 | FM 的结果只是一个数,信息太少 | 把两两交叉保留成向量,再送进多层网络 | 0.8129 | [论文](https://arxiv.org/abs/1708.05027 "Neural Factorization Machines for Sparse Predictive Analytics") |
| [DeepFM](DeepFM/) | 2017 | Wide & Deep 仍要人工设计交叉特征 | 用 FM 代替 Wide,和 Deep 共用 Embedding | 0.8103 | [论文](https://arxiv.org/abs/1703.04247 "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction") |

### 3. 更强的特征交叉

| 模型 | 年份 | 要解决的问题 | 做法 | 测试 AUC | 论文 |
| --- | --- | --- | --- | --- | --- |
| [DCN](DCN/) | 2017 | 想要高阶交叉,但参数不能太多 | 交叉层:每层都和最初的输入再乘一次 | 0.8048 | [论文](https://arxiv.org/abs/1708.05123 "Deep & Cross Network for Ad Click Predictions") |
| [xDeepFM](xDeepFM/) | 2018 | DCN 按单个数字交叉,不够合理 | 以整个特征向量为单位做高阶交叉(CIN) | 0.8047 | [论文](https://arxiv.org/abs/1803.05170 "xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems") |
| [AutoInt](AutoInt/) | 2019 | 不知道该让哪些特征交叉 | 用自注意力自动寻找相关的特征 | 0.8010 | [论文](https://arxiv.org/abs/1810.11921 "AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks") |
| [FiBiNET](FiBiNET/) | 2019 | 特征的重要性不同;点积太简单 | SENet 给特征加权 + 双线性交叉 | 0.8058 | [论文](https://arxiv.org/abs/1905.09433 "FiBiNET: Combining Feature Importance and Bilinear feature Interaction for Click-Through Rate Prediction") |
| [DLRM](DLRM/) | 2019 | 工业界需要简单、容易扩展的基线 | 数值特征也变成向量,所有向量两两点积 | 0.8017 | [论文](https://arxiv.org/abs/1906.00091 "Deep Learning Recommendation Model for Personalization and Recommendation Systems") |
| [AFN](AFN/) | 2020 | 交叉的阶数要人工规定 | 用对数和指数的技巧,让阶数也能学习 | 0.8056 | [论文](https://arxiv.org/abs/1909.03276 "Adaptive Factorization Network: Learning Adaptive-Order Feature Interactions") |
| [DCNV2](DCNV2/) | 2020 | DCN 的交叉层表达能力不够 | 交叉层的权重从向量变成矩阵 | 0.8059 | [论文](https://arxiv.org/abs/2008.13535 "DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems") |
| [MaskNet](MaskNet/) | 2021 | 多层网络只有加法 | 根据整条样本生成掩码,逐位相乘 | 0.8135 | [论文](https://arxiv.org/abs/2102.07619 "MaskNet: Introducing Feature-Wise Multiplication to CTR Ranking Models by Instance-Guided Mask") |
| [EDCN](EDCN/) | 2021 | DCN 的两个网络最后才合并,缺少交流 | 每一层都桥接两个网络,并用门控分配特征 | 0.8098 | [论文](https://doi.org/10.1145/3459637.3481915 "Enhancing Explicit and Implicit Feature Interactions via Information Sharing for Parallel Deep CTR Models") |
| [DPN](DPN/) | 2021 | 所有样本共用同一套网络权重 | 根据每条样本动态生成权重 | 0.8046 | [论文](https://arxiv.org/abs/2111.04983 "Dynamic Parameterized Network for CTR Prediction") |
| [DHEN](DHEN/) | 2022 | 没有一种交叉方法总是最好 | 每层同时使用多种交叉模块,再层层叠加 | 0.8178 | [论文](https://arxiv.org/abs/2203.11014 "DHEN: A Deep and Hierarchical Ensemble Network for Large-Scale Click-Through Rate Prediction") |
| [FinalMLP](FinalMLP/) | 2023 | 复杂的交叉结构真的必要吗 | 两个普通多层网络 + 特征门控 + 双线性融合 | 0.8124 | [论文](https://arxiv.org/abs/2304.00902 "FinalMLP: An Enhanced Two-Stream MLP Model for CTR Prediction") |
| [GDCN](GDCN/) | 2023 | 交叉层多了,噪声也多 | 给 DCN-V2 的交叉层加门控 | 0.8046 | [论文](https://arxiv.org/abs/2311.04635 "Towards Deeper, Lighter and Interpretable Cross Network for CTR Prediction") |
| [ClickPrompt](ClickPrompt/) | 2023 | 编号特征没有语义 | 用 BERT 预训练 CTR 模型,上线时去掉 BERT | 0.8168 | [论文](https://arxiv.org/abs/2310.09234 "ClickPrompt: CTR Models are Strong Prompt Generators for Adapting Language Models to CTR Prediction") |
| [KarSein](KarSein/) | 2024 | 固定的激活函数不够灵活 | 连激活函数的形状也一起学习(KAN 网络) | 0.8177(学习率 0.003) | [论文](https://arxiv.org/abs/2408.08713 "Beyond KAN: Introducing KarSein for Adaptive High-Order Feature Interaction Modeling in CTR Prediction") |
| [Wukong](Wukong/) | 2024 | 推荐模型变大后效果很快到顶 | 堆叠相同的 FM 层,交叉阶数每层翻倍 | 0.8122 | [论文](https://arxiv.org/abs/2403.02545 "Wukong: Towards a Scaling Law for Large-Scale Recommendation") |

除特别说明外,数据、切分、轮数(6 轮)和学习率(0.001)都相同。FNN 另外多训练了 3 轮 FM。

### 4. 综合练习

[NN](NN/):普通的多层网络,训练和测试都**去掉了 3 分的样本**(3 分是模棱两可的评价),AUC 达到 0.8989。
任务变简单了,所以不能和上面的模型比较;同一个模型在包含 3 分的测试集上是 0.7999。

## 二、用户行为序列类精排模型

除了用户和电影的特征,还使用用户**之前看过的电影**。主要区别是:**怎样从历史中提取兴趣**。

| 模型 | 年份 | 要解决的问题 | 做法 | 测试 AUC | 论文 |
| --- | --- | --- | --- | --- | --- |
| [DIN](DIN/) | 2018 | 候选不同,应该关注的历史也不同 | 用注意力给历史行为加权 | 0.7964 | [论文](https://arxiv.org/abs/1706.06978 "Deep Interest Network for Click-Through Rate Prediction") |
| [DIEN](DIEN/) | 2019 | 兴趣会随时间变化 | 用 GRU 学习兴趣的演变 | 0.7993 | [论文](https://arxiv.org/abs/1809.03672 "Deep Interest Evolution Network for Click-Through Rate Prediction") |
| [BST](BST/) | 2019 | 历史行为之间也有关系 | 用 Transformer 处理行为序列 | 0.7988 | [论文](https://arxiv.org/abs/1905.06874 "Behavior Sequence Transformer for E-commerce Recommendation in Alibaba") |
| [MIMN](MIMN/) | 2019 | 历史越长,线上越慢 | 把历史压缩进固定大小的记忆 | 0.7956 | [论文](https://arxiv.org/abs/1905.09248 "Practice on Long Sequential User Behavior Modeling for Click-Through Rate Prediction") |
| [DMR](DMR/) | 2020 | 精排模型没有直接用上 "匹配程度" | 把召回的匹配分数作为精排的特征 | 0.7956 | [论文](https://doi.org/10.1609/aaai.v34i01.5346 "Deep Match to Rank Model for Personalized Click-Through Rate Prediction") |
| [SIM](SIM/) | 2020 | 历史有上万条,无法全部计算 | 先检索相关的行为,再做注意力 | 0.7979 | [论文](https://arxiv.org/abs/2006.05639 "Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction") |
| [CAN](CAN/) | 2020 | 给每一对商品存向量,参数太多 | 每个候选有自己的小网络,历史通过它 | 0.7907 | [论文](https://arxiv.org/abs/2011.05625 "CAN: Feature Co-Action for Click-Through Rate Prediction") |
| [ETA](ETA/) | 2021 | SIM 的检索规则和模型无关 | 用 SimHash 指纹检索,和模型一起更新 | 0.7969 | [论文](https://arxiv.org/abs/2108.04468 "End-to-End User Behavior Retrieval in Click-Through Rate Prediction Model") |
| [SDIM](SDIM/) | 2022 | 连注意力也嫌慢 | 哈希签名相同的历史直接相加 | 0.7985 | [论文](https://arxiv.org/abs/2205.10249 "Sampling Is All You Need on Modeling Long-Term User Behaviors for CTR Prediction") |
| [TWIN](TWIN/) | 2023 | SIM 两个阶段的标准不一致 | 两个阶段使用同一个相关度函数 | 0.7984 | [论文](https://arxiv.org/abs/2302.02352 "TWIN: TWo-stage Interest Network for Lifelong User Behavior Modeling in CTR Prediction at Kuaishou") |
| [TransAct](TransAct/) | 2023 | 用户不喜欢什么也很重要 | 区分动作类型,用 Transformer 处理实时行为 | 0.8088(历史含不喜欢的) | [论文](https://arxiv.org/abs/2306.00248 "TransAct: Transformer-based Realtime User Action Model for Recommendation at Pinterest") |

每个用户按时间切分(用过去预测未来),比上一类的随机切分更难,所以**两类的 AUC 不能互相比较**。

## 三、多任务和多场景模型

- **多任务**:一个模型同时预测多个目标。这里是 like(评分 >= 4)和 love(评分 == 5)。
- **多场景**:一个模型同时服务多个频道。MovieLens 没有场景信息,这里按电影类型**模拟**了四个频道。

| 模型 | 年份 | 要解决的问题 | 做法 | like AUC | love AUC | 论文 |
| --- | --- | --- | --- | --- | --- | --- |
| [ESMM](ESMM/) | 2018 | 转化样本少,而且只来自点击过的用户 | P(点击且购买) = P(点击) x P(购买) | 0.7833* | 0.7929* | [论文](https://arxiv.org/abs/1804.07931 "Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate") |
| [MMOE](MMOE/) | 2018 | 多个任务共用底层,会互相干扰 | 多个专家网络,每个任务用门控自己组合 | 0.7844* | 0.7948* | [论文](https://doi.org/10.1145/3219819.3220007 "Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts") |
| [PLE](PLE/) | 2020 | MMOE 的专家全部共享,干扰仍然存在 | 增加任务专属的专家,并分层提取 | 0.7859* | 0.7956* | [论文](https://doi.org/10.1145/3383313.3412236 "Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations") |
| [AITM](AITM/) | 2021 | 行为有先后顺序,越往后样本越少 | 把前一步的信息传给后一步 | 0.8002 | 0.8107 | [论文](https://arxiv.org/abs/2105.08489 "Modeling the Sequential Dependence among Audience Multi-step Conversions with Multi-task Learning in Targeted Display Advertising") |
| [STAR](STAR/) | 2021 | 多个场景,共用或分开训练都不好 | 实际权重 = 共享权重 x 场景权重 | 0.8162 | — | [论文](https://arxiv.org/abs/2101.11427 "One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction") |
| [M2M](M2M/) | 2022 | 给每个场景单独准备参数太多 | 根据场景现场生成网络的权重 | 0.8083 | 0.8177 | [论文](https://doi.org/10.1145/3488560.3498479 "Leaving No One Behind: A Multi-Scenario Multi-Task Meta Learning Approach for Advertiser Modeling") |
| [PEPNet](PEPNet/) | 2023 | 不同场景、不同用户需要不同的网络 | 用门控缩放 Embedding 和每一层的输出 | 0.8041 | 0.8132 | [论文](https://arxiv.org/abs/2302.01115 "PEPNet: Parameter and Embedding Personalized Network for Infusing with Personalized Prior Information") |
| [HiNet](HiNet/) | 2023 | 场景和任务混在一起,互相干扰 | 先提取场景信息,再提取任务信息 | 0.8092 | 0.8181 | [论文](https://arxiv.org/abs/2303.06095 "HiNet: Novel Multi-Scenario & Multi-Task Learning with Hierarchical Information Extraction") |

- 带 * 的三个模型 Embedding 初始值较大,AUC 偏低,**不能和其他几个比较**(见下面的 "几点经验")。
- M2M、PEPNet、HiNet 是 3 个随机种子的平均。同样条件下,普通多任务网络是 like 0.8042、love 0.8141。

## 四、精排中的专题

这些不是新的模型结构,而是真实系统中经常要处理的问题。

| 项目 | 要解决的问题 | 做法 | 结果 | 论文 |
| --- | --- | --- | --- | --- |
| [PositionBias](PositionBias/) | 排在前面的更容易被点击,模型会学偏 | PAL(概率相乘)、YouTube 浅塔(分数相加) | 真实喜好 AUC:不处理 0.7347,PAL 0.7794,浅塔 0.7804 | [PAL](https://doi.org/10.1145/3298689.3347033 "PAL: a position-bias aware learning framework for CTR prediction in live recommender systems")、[YouTube](https://doi.org/10.1145/3298689.3346997 "Recommending what video to watch next: a multitask ranking system") |
| [Calibration](Calibration/) | AUC 高不代表概率准 | 公式修正、Platt 缩放、保序回归 | 校准误差 ECE:0.2449 -> 0.0060(保序回归) | [神经网络校准](https://arxiv.org/abs/1706.04599 "On Calibration of Modern Neural Networks")、[保序回归](https://doi.org/10.1145/775047.775151 "Transforming classifier scores into accurate multiclass probability estimates") |
| [PFD](PFD/) | 有些特征效果好,但线上用不了 | 老师用这些特征,学生模仿老师 | 学生 AUC:0.8037 -> 0.8065 | [论文](https://arxiv.org/abs/1907.05171 "Privileged Features Distillation at Taobao Recommendations") |
| [RocketLaunching](RocketLaunching/) | 线上只能用小网络 | 训练时让大网络陪小网络一起学 | 小网络 AUC:0.7932 -> 0.7993 | [论文](https://arxiv.org/abs/1708.04106 "Rocket Launching: A Universal and Efficient Framework for Training Well-performing Light Net") |

位置偏差使用模拟的展示位置和点击;校准专题的训练集人为丢掉了 80% 的负样本。

## 五、召回和序列推荐

### 1. 召回

任务:从全部 3883 部电影中,找出用户可能喜欢的几十部。
指标是 Recall@50:有多少比例的用户,他下一部喜欢的电影出现在召回的前 50 部里。
作为对照,给所有人推荐最热门的电影,Recall@50 是 0.1390。

**协同过滤和矩阵分解**:只用 "谁喜欢了什么"。前三个只靠统计,不用训练。

| 模型 | 年份 | 要解决的问题 | 做法 | Recall@50 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [UserCF](UserCF/) | 1994 | 不了解用户,怎样推荐 | 找口味相似的人,推荐他们喜欢的 | 0.2494 | [论文](https://doi.org/10.1145/192844.192905 "GroupLens: an open architecture for collaborative filtering of netnews") |
| [ItemCF](ItemCF/) | 2001 | 用户太多、兴趣变化快 | 找和最近喜欢的电影相似的 | 0.3253 | [论文](https://doi.org/10.1145/371920.372071 "Item-based collaborative filtering recommendation algorithms") |
| [Swing](Swing/) | 2020 | ItemCF 中每个人的贡献都一样 | 共同爱好少的两个人都喜欢,才更说明问题 | 0.2777 | [论文](https://arxiv.org/abs/2010.05525 "Large Scale Product Graph Construction for Recommendation in E-commerce") |
| [ALS](ALS/) | 2008 | 只有行为、没有评分 | 给 "喜欢过" 更大的权重,交替用公式求解 | 0.2913 | [论文](https://doi.org/10.1109/ICDM.2008.22 "Collaborative Filtering for Implicit Feedback Datasets") |
| [BPR](BPR/) | 2009 | 没看过不等于不喜欢 | 只要求喜欢的比没看过的分数高 | 0.1944 | [论文](https://arxiv.org/abs/1205.2618 "BPR: Bayesian Personalized Ranking from Implicit Feedback") |
| [EASE](EASE/) | 2019 | 相似度只靠统计,不是最优 | 用一个公式直接解出最优的权重表 | 0.2974 | [论文](https://arxiv.org/abs/1905.03375 "Embarrassingly Shallow Autoencoders for Sparse Data") |
| [NCF](NCF/) | 2017 | 点积的匹配规则是固定的 | 用神经网络代替点积(电影很多时不适合召回) | 0.2392 | [论文](https://arxiv.org/abs/1708.05031 "Neural Collaborative Filtering") |

**向量召回**:把用户和电影都变成向量,线上用向量检索快速查找。这是最常用的一类。

| 模型 | 年份 | 要解决的问题 | 做法 | Recall@50 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [FMRecall](FMRecall/) | 2010 | 精排的 FM 不能直接检索 | 把 FM 拆成用户向量和电影向量 | 0.2357 | [论文](https://doi.org/10.1109/ICDM.2010.127 "Factorization Machines") |
| [DSSM](DSSM/) | 2013 | 想提前算好电影向量 | 用户塔和电影塔各输出一个向量,做点积 | 0.1943 | [论文](https://doi.org/10.1145/2505515.2505665 "Learning deep structured semantic models for web search using clickthrough data") |
| [Item2Vec](Item2Vec/) | 2016 | 只有行为记录,没有其他特征 | 把用户喜欢的电影当成一句话,套用 word2vec | 0.2837 | [论文](https://arxiv.org/abs/1603.04259 "Item2Vec: Neural Item Embedding for Collaborative Filtering") |
| [YoutubeDNN](YoutubeDNN/) | 2016 | 用户有了新行为,向量却不会变 | 用历史的平均代替 `user_id` 来表示用户 | 0.3188 | [论文](https://doi.org/10.1145/2959100.2959190 "Deep Neural Networks for YouTube Recommendations") |
| [MultVAE](MultVAE/) | 2018 | 线性模型表达能力有限 | 变分自编码器:压缩用户的喜好,再还原 | 0.2754 | [论文](https://arxiv.org/abs/1802.05814 "Variational Autoencoders for Collaborative Filtering") |
| [TwoTower](TwoTower/) | 2019 | 批内负采样会过度压低热门电影 | 分数减去 log(出现的概率) | 0.2262 | [论文](https://doi.org/10.1145/3298689.3346996 "Sampling-bias-corrected neural modeling for large corpus item recommendations") |

**图召回**:把用户行为看成一张图,利用间接的关系。

| 模型 | 年份 | 要解决的问题 | 做法 | Recall@50 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [DeepWalk](DeepWalk/) | 2014 | 只能发现直接的关系 | 在图上随机游走,再用 word2vec 学习 | 0.3135 | [论文](https://arxiv.org/abs/1403.6652 "DeepWalk: Online Learning of Social Representations") |
| [EGES](EGES/) | 2018 | 冷门商品的向量学不好 | 加入类型、年代等附加信息 | 0.2575 | [论文](https://arxiv.org/abs/1803.02349 "Billion-scale Commodity Embedding for E-commerce Recommendation in Alibaba") |
| [PinSage](PinSage/) | 2018 | 图太大,无法整张计算 | 每个节点只看最重要的几个邻居 | 0.3892 | [论文](https://arxiv.org/abs/1806.01973 "Graph Convolutional Neural Networks for Web-Scale Recommender Systems") |
| [NGCF](NGCF/) | 2019 | 行为只通过损失函数影响向量 | 让向量在用户和电影的图上传播 | 0.2266 | [论文](https://arxiv.org/abs/1905.08108 "Neural Graph Collaborative Filtering") |
| [LightGCN](LightGCN/) | 2020 | NGCF 太复杂 | 去掉参数矩阵和激活函数,只保留传播 | 0.2140 | [论文](https://arxiv.org/abs/2002.02126 "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation") |

**考虑顺序和多个兴趣**:使用最近的历史,而且知道先后顺序或区分不同的兴趣。

| 模型 | 年份 | 要解决的问题 | 做法 | Recall@50 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [GRU4Rec](GRU4Rec/) | 2016 | 取平均丢掉了顺序 | 用 GRU 按顺序读历史 | 0.4914 | [论文](https://arxiv.org/abs/1511.06939 "Session-based Recommendations with Recurrent Neural Networks") |
| [SDM](SDM/) | 2019 | 新旧行为应该区别对待 | 短期兴趣和长期兴趣用门控融合 | 0.4947 | [论文](https://arxiv.org/abs/1909.00385 "SDM: Sequential Deep Matching Model for Online Large-scale Recommender System") |
| [MIND](MIND/) | 2019 | 一个向量装不下多种兴趣 | 用动态路由把历史分组,每组一个兴趣向量 | 0.2360 | [论文](https://arxiv.org/abs/1904.08030 "Multi-Interest Network with Dynamic Routing for Recommendation at Tmall") |
| [ComiRec](ComiRec/) | 2020 | 多个兴趣合并时,结果容易单一 | 自注意力提取多个兴趣,合并时控制多样性 | 0.3965 | [论文](https://arxiv.org/abs/2005.09347 "Controllable Multi-Interest Framework for Recommendation") |

**索引结构**:不受点积的限制,可以用复杂的模型来检索。

| 模型 | 年份 | 要解决的问题 | 做法 | Recall@50 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [TDM](TDM/) | 2018 | 双塔最后只能做点积 | 把电影放在一棵树上,从上往下逐层查找 | 0.3175 | [论文](https://arxiv.org/abs/1801.02294 "Learning Tree-based Deep Model for Recommender Systems") |

这些模型的数据切分和指标相同,但轮数、学习率和负采样不完全相同,大多只训练了一次,不要当成严格的排名。
从中可以看出几点:

- **先和简单的方法比**。ItemCF 不用训练,Recall@50 就有 0.3253,超过了很多神经网络。
- **"最近看了什么" 最关键**。成绩最好的 SDM 和 GRU4Rec 都知道先后顺序。ItemCF 只看最近 3 部时最好,看全部历史时差很多。
  不过 MovieLens 的用户常常一口气评很多电影,放大了这个优势,见 [SDM](SDM/) 的分析。
- **训练细节的影响可能比换模型还大**。TwoTower 去掉一行偏差修正,结果就比热门推荐还差。
- **复杂的模型不一定更好**。[MIND](MIND/) 的多兴趣、[EGES](EGES/) 的附加信息在这里都没有带来提升,
  它们是为规模大得多的真实业务设计的,具体原因见各自的 README。

### 2. 序列推荐

任务:根据看过的电影,预测下一部看什么。指标是 NDCG@10:不仅要猜中,还要排得靠前。

| 模型 | 年份 | 任务 | 做法 | 结果 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [SASRec](SASRec/) | 2018 | 预测下一部看什么 | Transformer,每个位置只能看左边 | NDCG@10 0.1471(热门推荐 0.0146) | [论文](https://arxiv.org/abs/1808.09781 "Self-Attentive Sequential Recommendation") |
| [BERT4Rec](BERT4Rec/) | 2019 | 预测下一部看什么 | 遮住几部电影,左右都看,猜出来 | NDCG@10 0.1215(没有训练充分) | [论文](https://arxiv.org/abs/1904.06690 "BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer") |

## 六、重排

精排给每部电影单独打分,重排考虑**电影之间的影响**,决定整个列表怎么排。

### 1. 多样性重排

任务:从用户的 50 部候选中选出 20 部,既要喜欢,又不能太相似。不用训练,只要在验证集上选一个参数。
规则是 NDCG 最多下降 1%,在此前提下选最多样的。

| 模型 | 年份 | 要解决的问题 | 做法 | NDCG@20 | 多样性 | 相邻相似度 | 论文 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 不重排 | — | — | 直接用精排的顺序 | 0.7473 | 0.6304 | 0.3846 | — |
| [MMR](MMR/) | 1998 | 分数高的常常是同一类 | 减去和已选电影的最大相似度 | 0.7418 | 0.6647 | 0.3156 | [论文](https://doi.org/10.1145/290941.291025 "The use of MMR, diversity-based reranking for reordering documents and producing summaries") |
| [DPP](DPP/) | 2018 | MMR 只看最像的那一部 | 用行列式(体积)衡量整组电影 | 0.7443 | 0.6683 | 0.2937 | [论文](https://arxiv.org/abs/1709.05135 "Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity") |
| [SSD](SSD/) | 2021 | 信息流很长,用户只记得最近几条 | 只要求滑动窗口内不重复 | 0.7414 | 0.6796 | 0.2578 | [论文](https://arxiv.org/abs/2107.05204 "Sliding Spectrum Decomposition for Diversified Recommendation") |

多样性越大越好,相邻相似度越小越好。

### 2. 用模型重排

任务:调整 20 部电影的顺序,让前 10 部的点击最多。
点击是**模拟**的:连续看到相似的电影会 "腻"。指标是把新列表展示给模拟用户后的平均点击数(3 个随机种子的平均)。

| 模型 | 年份 | 要解决的问题 | 做法 | 点击数 | 论文 |
| --- | --- | --- | --- | --- | --- |
| 不重排 | — | — | 直接用精排的顺序 | 4.03 | — |
| 单独打分(对照) | — | — | 输入相同,但不看其他电影 | 4.10 | — |
| [DLCM](DLCM/) | 2018 | 精排不知道列表里还有什么 | 用 GRU 概括整个列表,再重新打分 | 4.16 | [论文](https://arxiv.org/abs/1804.05936 "Learning a Deep Listwise Context Model for Ranking Refinement") |
| [SetRank](SetRank/) | 2020 | 结果不应该受输入顺序影响 | 自注意力,不加位置向量 | 4.16 | [论文](https://arxiv.org/abs/1912.05891 "SetRank: Learning a Permutation-Invariant Ranking Model for Information Retrieval") |
| [PRM](PRM/) | 2019 | GRU 只能依次传递信息 | Transformer + 位置 + 个性化向量 | 4.22 | [论文](https://arxiv.org/abs/1904.06813 "Personalized Re-ranking for Recommendation") |
| [Seq2Slate](Seq2Slate/) | 2018 | 排序后上下文变了,分数不再准确 | 一部一部地选,每一步重新打分 | 4.30 | [论文](https://arxiv.org/abs/1810.02019 "Seq2Slate: Re-ranking and Slate Optimization with RNNs") |
| [GeneratorEvaluator](GeneratorEvaluator/) | 2021 | 同上 | 生成多种排法,给完整的列表打分,选最好的 | 4.50 | [论文](https://arxiv.org/abs/2102.12057 "Revisit Recommender System in the Permutation Prospective") |

- **没有上下文的影响,重排就学不到东西**。用真实评分训练时,这些模型和不重排没有区别,所以才需要模拟。
- **先和简单的方法比**。在这个模拟环境中,只用 MMR 就有 4.46,超过了 PRM 和 Seq2Slate。
- 模拟的用户很简单,这里的提升幅度不能代表真实系统。

## 七、评分预测

| 模型 | 年份 | 任务 | 做法 | 结果 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [GLocalK](GLocalK/) | 2021 | 预测具体评几分 | 自编码器补全评分表,用两种核函数改进 | RMSE 0.8384(越小越好;电影平均分 0.9787) | [论文](https://arxiv.org/abs/2108.12184 "GLocal-K: Global and Local Kernels for Recommender Systems") |

## 八、基础:词向量

不是推荐模型,但 Item2Vec、DeepWalk、EGES 都用了它的训练方法。学召回之前可以先看。

| 模型 | 年份 | 任务 | 做法 | 结果 | 论文 |
| --- | --- | --- | --- | --- | --- |
| [word2vec](word2vec/) | 2013 | 给每个词学一个向量 | 用中间的词猜周围的词,负采样加快训练 | 词类比正确率 0.2657(不做向量加减 0.0887) | [Skip-gram](https://arxiv.org/abs/1301.3781 "Efficient Estimation of Word Representations in Vector Space")、[负采样](https://arxiv.org/abs/1310.4546 "Distributed Representations of Words and Phrases and their Compositionality") |

---

## 怎样看待这些结果

### 随机波动有多大

同一个模型只换随机种子,结果也会变:

| 模型 | 3 个随机种子的平均 | 范围 |
| --- | --- | --- |
| 普通多层网络(对照) | 0.8039 | 0.8018 ~ 0.8067 |
| DCN-V2 | 0.8060 | 0.8051 ~ 0.8072 |
| GDCN | 0.8064 | 0.8050 ~ 0.8072 |
| DeepFM | 0.8093 | 0.8082 ~ 0.8100 |
| PNN | 0.8160 | 0.8149 ~ 0.8174 |
| DHEN | 0.8172 | 0.8169 ~ 0.8178 |

同一个模型的最高和最低能相差 0.001~0.005,所以:

- **相差千分之几,不能说明谁更强**。表中大多数模型只训练了一次。
- PNN 和 DHEN 确实比普通多层网络好,差距约 0.01,3 个种子都是如此。
- GDCN 和 DCN-V2 没有区别。

### 几点经验

1. **初始化的影响可能比换模型还大**。只把 Embedding 的初始值从标准差 1 改成 0.01,
   MMOE 的 like AUC 就从 0.7844 升到 0.8019,PLE 从 0.7859 升到 0.8037(3 个随机种子平均)。
2. **复杂的模型不一定更好**。PEPNet 在这里和普通多任务网络持平,CAN 比 DIN 还低一些。
   它们是为海量数据和真实业务设计的,在 100 万条数据上发挥不出来。
3. **数据和任务的设定很重要**。去掉 3 分的样本后 AUC 就从 0.80 升到 0.90,模型并没有变强。
   看论文时要先确认数据处理是否相同。
4. **长历史模型的主要优势是速度**。ETA、SDIM、TWIN 解决的是线上来不及计算的问题,离线 AUC 看不出来。

### 和论文的区别

为了容易理解,所有模型都做了简化:每部电影大多只用第一个类型,没有仔细调参,很多论文中的细节没有实现。
每个目录的 README 都列出了具体的取舍。**这里的结果不能代表模型在论文或真实系统中的水平。**
