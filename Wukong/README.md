# Wukong(悟空) 精排入门示例(PyTorch + MovieLens-1M)

Meta 2024 年提出:像大语言模型一样,通过堆叠相同的层来提升推荐模型。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 wukong.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
         +-> FM 模块:两两点积 -> 小网络 -> 4 个新向量 --+
输入 ----+                                               +--> 残差 -> 归一化 -> 下一层
         +-> 线性压缩:加权组合 --------> 4 个新向量 ----+
```

- 每一层都让交叉的最高阶数翻倍:第 1 层二阶,第 2 层四阶,第 3 层八阶。
- **规模定律**(scaling law):论文发现只要加大模型,效果就能持续提升,而以前的模型很快就到顶了。

## 参考结果(CPU)

| 模型 | 测试集 AUC |
| --- | --- |
| LR | 0.7822 |
| FM | 0.7963 |
| AFM | 0.7992 |
| AutoInt | 0.8010 |
| DLRM | 0.8017 |
| DPN | 0.8046 |
| GDCN | 0.8046 |
| xDeepFM | 0.8047 |
| DCN | 0.8048 |
| AFN | 0.8056 |
| FiBiNET | 0.8058 |
| DCNV2 | 0.8059 |
| FNN | 0.8089 |
| FFM | 0.8090 |
| EDCN | 0.8098 |
| DeepFM | 0.8103 |
| **Wukong** | **0.8122** |
| FinalMLP | 0.8124 |
| NFM | 0.8129 |
| MaskNet | 0.8135 |
| ClickPrompt(DCN-V2 + BERT 预训练) | 0.8168 |
| KarSein(学习率 0.003) | 0.8177 |
| PNN | 0.8177 |
| DHEN | 0.8178 |

各模型的数据、切分和训练轮数(6 轮)都相同,学习率除 KarSein 外都是 0.001。
只训练一次的结果有波动,相差千分之几不能说明谁更强,详见上一级 README 的 "随机波动有多大"。

## 为了简单做的取舍

- 这里只有 3 层、每层 8 个向量,数据也只有 100 万条。规模定律需要海量数据和很大的模型,这里无法验证。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Wukong: Towards a Scaling Law for Large-Scale Recommendation](https://arxiv.org/abs/2403.02545)
