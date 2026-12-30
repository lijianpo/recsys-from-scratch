# ClickPrompt 精排入门示例(PyTorch + MovieLens-1M)

把 CTR 模型当作语言模型的 "软提示"(soft prompt)生成器:让 CTR 模型借助 BERT 学到的语义知识,
但预测时只用 CTR 模型,不需要 BERT,所以线上速度不受影响。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 先预训练再微调,保存模型到 clickprompt.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集和 BERT-tiny 都放在上一级的公共目录 `../data/`。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读。

## 核心思想

普通 CTR 模型只知道 "电影 1193 的编号是 1193",不知道 "animation 和 children's 意思相近"。
ClickPrompt 让语言模型把这类常识教给 CTR 模型,做法分两步:

**第一步:预训练(PA-MLM,prompt-augmented 掩码语言建模)**

```
ID 特征 -> CTR 模型 -> 表示 q -> 提示生成网络 -> 每层 2 个软提示 --+
                                                                 |
"user id is [MASK]. ... movie title is toy [MASK]." -> BERT(每层前面插入软提示)
                                                                 |
                                            猜出被遮住的词 <-------+
```

- 每条样本先写成一句话:`user id is 12. gender is female. age is 25-34. occupation is programmer.
  movie title is toy story (1995). genre is animation, children's, comedy.`
- 随机遮住 15% 的词,让 BERT 猜。被遮住的往往正是 ID、年龄这些信息,
  BERT 只能从软提示里找答案,于是 CTR 模型必须把这些信息编码进软提示。
- 反过来,BERT 的语义知识也通过梯度传回 CTR 模型的 Embedding。
- 软提示是一串向量,不是真实的词,所以叫 "软" 提示。每一层都插入,比只在输入层插入效果好。

**第二步:微调**

丢掉 BERT,只拿预训练好的 CTR 模型继续训练点击预测(论文中的 w/o PLM 方式)。
这样线上推理和普通 CTR 模型完全一样。

## 参考结果(CPU)

任务:预测是否喜欢(评分 >= 4),随机按 8:1:1 切分;微调 6 轮,和 `DCNV2` 目录设置完全相同。

| 模型 | 测试集 AUC |
| --- | --- |
| DCN-V2(不预训练,见 DCNV2 目录) | 0.8059 |
| ClickPrompt(同样的 CTR 模型 + 预训练) | **0.8168** |

预训练的掩码损失从 1.32 降到 0.43,说明软提示确实带上了样本信息。
两个模型结构、数据、训练轮数都一样,差别只来自预训练,所以这个提升是可信的;
不过每个只跑了一次,具体数值会有波动。

## 为了简单做的取舍

- 语言模型用 BERT-tiny(2 层、128 维、440 万参数),论文用的是 RoBERTa-base。
  BERT 越小,能教给 CTR 模型的知识越少。
- 预训练只用 20 万条样本、1 轮(CPU 上约 8 分钟),论文在全量数据上训练多轮。
- 每层 2 个软提示,论文做过 1~8 个的对比。
- 只实现了 w/o PLM 的微调方式,没有实现线上也带语言模型的版本。
- 随机切分数据,每部电影只取第一个类型(和其他精排目录保持一致)。

## 论文

- [ClickPrompt: CTR Models are Strong Prompt Generators for Adapting Language Models to CTR Prediction](https://arxiv.org/abs/2310.09234)
