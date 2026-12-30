# 从比较模型到运行推荐系统

这条路线有六个阶段，共 20 个练习。每个阶段可以单独学。想先看到结果，直接启动 [选片室](Demo/README.md)。想知道一部电影为什么入选，就沿着 [完整链路的 recommend 函数](RecSysPipeline/model.py) 走一遍。

## 在仓库根目录运行

```bash
# 仓库已有的公共虚拟环境。换机器时按根目录 README 创建环境。
source ~/venvs/torch/bin/activate
python -m pip install -r stages/requirements.txt

python stages/run.py                       # 列出路线
python stages/run.py --stage 2             # 训练和测试第二阶段的四个练习
python stages/run.py --stage 2 --test-only # 复用已有权重
python stages/run.py --all                 # 按阶段全部运行，不启动常驻服务
python -m unittest discover -s stages/tests -v
```

也可以只学一个项目。例如在仓库根目录运行 `python stages/MultiRecall/train.py`，然后运行 `python stages/MultiRecall/test.py`。进入对应目录后运行 `python train.py` 和 `python test.py` 也可以。各目录有单独的依赖清单，请保留仓库目录结构。

训练结果默认保存在各自目录下的 `result.pt`，重跑会替换上一次实验。原来 85 个练习的权重不受影响。服务和页面共用 `RecSysPipeline/result.pt`。第一次运行需要 MovieLens 的练习时会自动下载，离线环境可按 [安装说明](../README.md#安装) 准备数据。

## 先看哪一段代码

| 阶段 | 建议的阅读顺序 | 做一次小实验 |
| --- | --- | --- |
| 1 · 评估 | [Metrics](Metrics/) → [Benchmark](Benchmark/) → [NegativeSampling](NegativeSampling/) → [MultiRecall](MultiRecall/) | 固定 50 个名额，比较单路和融合召回 |
| 2 · 实践 | [ColdStart](ColdStart/) → [FeatureEngineering](FeatureEngineering/) → [MultiObjective](MultiObjective/) → [Distillation](Distillation/) | 只给用户模型一部喜欢的电影，观察候选有什么变化 |
| 3 · 链路 | [FaissRecall](FaissRecall/) → [CoarseRanking](CoarseRanking/) → [RecSysPipeline](RecSysPipeline/) | 数一数从 500 部缩到 20 部时，每一步失去多少目标 |
| 4 · 反馈 | [ExploreExploit](ExploreExploit/) → [ABTest](ABTest/) → [SampleBias](SampleBias/) | 把模拟流量减半，比较显著比例 |
| 5 · 生成与序列 | [VQVAE](VQVAE/) → [RQVAE](RQVAE/) → [TIGER](TIGER/) → [HSTU](HSTU/) | 对照生成语义 ID 与直接给电影打分两条路线 |
| 6 · 推理 | [ModelServing](ModelServing/) → [Demo](Demo/) | 把 λ 调到 1，检查前 20 部电影的顺序 |

### 注释里的形状符号

代码用 `# [B, L, D]` 这样的注释标出张量形状，不同文件里的符号含义一致。

| 符号 | 含义 |
| --- | --- |
| `N` | 样本数，一行是一次评分或一个训练窗口 |
| `B` | 一批的行数，通常一行是一位用户，VQ-VAE 和 RQ-VAE 中是一部电影 |
| `L` | 历史长度，默认 20 |
| `K`、`k` | 候选数或推荐条数 |
| `D` | 向量维度 |

`[N, 6]，[N]` 表示一行代码同时得到两个张量。`[B, 1] → [B]` 表示形状的变化。

## 如何读懂结果

### 同一个用户沿时间切分

[公共数据代码](common/data.py) 按用户将 1,000,209 条评分大致切成 80% 训练、10% 验证、10% 测试。落在边界的同一秒评分归到同一段。实际为 808,668、99,727、91,814 条，个别用户的验证段或测试段可能为空。

- **精排**使用每一条评分。评分至少 4 分为喜欢，5 分为非常喜欢。特征包括用户 ID、性别、年龄、职业、电影 ID 和第一种电影类型。
- **召回和全链路**每位用户在待评估段取第一部高分电影作目标。没有高分的用户不计入。测试集共 5,342 个查询，用户历史来自训练和验证段，模型参数只从训练段学习。已评分的电影全部过滤，包括低分电影。一个目标排在第 2 名，Recall@10 记 1，NDCG@10 记约 0.631。
- **多目标融合**只在有评分的候选内计算分级 NDCG。**冷启动**另留出用户和电影。**量化**按电影留出重建测试集。**第四阶段**模拟反馈，便于知道真实期望值。
- 这是按用户切分的离线练习。不同用户的截止时刻不同，同一段内同秒评分沿用原始顺序。评分时间未必是观影时间。旧目录的随机切分、末次正反馈和新协议有差异，跨协议的数值不能直接排名。

### 一个贯穿全流程的例子

| 候选阶段 | 候选数 | 命中目标的用户数 | Recall |
| --- | ---: | ---: | ---: |
| 四路合并 | 500 | 4,411 | 82.57% |
| 粗排 | 100 | 2,605 | 48.76% |
| 精排 | 50 | 1,742 | 32.61% |
| 精排直接截断 | 20 | 991 | 18.55% |
| MMR 重排 | 20 | 990 | 18.53% |
| **基线** 召回直接截断 | 100 | 2,702 | 50.58% |
| **基线** 召回直接截断 | 50 | 1,984 | 37.14% |
| **基线** 召回直接截断 | 20 | 1,184 | 22.16% |

**多几层不一定更好。** 相同名额下，直接截取召回结果比经过粗排、精排命中更多。原因很可能是模型的训练目标和这里的评估目标不同，详见 [完整链路的说明](RecSysPipeline/README.md#多几层结果反而变差了)。

“精排直接截断”和“MMR 重排”是同一批 50 部电影的两种选法。MMR 让列表多样性从 0.6179 变为 0.6462。比较算法时要固定候选数和用户。候选逐层变少时，Recall 的变化同时受筛选名额和排序质量影响。

以上数字为本仓库 CPU 参考运行，默认种子 42。Benchmark 额外使用 43、44，第四阶段按项目重复模拟。运行时间受硬件和线程数影响。所有结果只用于理解本次实验。
