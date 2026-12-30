# FFM 精排入门示例(PyTorch + MovieLens-1M)

域感知因子分解机:同一个特征和不同种类的特征交叉时,使用不同的向量。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 ffm.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
FM :  user_id 只有 1 个向量,和 movie_id、genre 交叉时都用它
FFM:  user_id 有多个向量,和 movie_id 交叉用一个,和 genre 交叉用另一个
```

- "域"(field)就是特征的种类,例如 user_id 是一个域,genre 是另一个域。
- 优点:更精细。它在 Criteo 和 Avazu 的点击率预测比赛中成绩很好。
- 缺点:参数量约为 FM 的 "域的个数" 倍,特征多时很占内存。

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
| **FFM** | **0.8090** |
| EDCN | 0.8098 |
| DeepFM | 0.8103 |
| Wukong | 0.8122 |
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

- 每个向量长度为 4(FM 目录中是 16),因为每个特征要存 6 个向量。
- 没有实现 libffm 的样本归一化等工程细节。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Field-aware Factorization Machines for CTR Prediction](https://doi.org/10.1145/2959100.2959134)

`doi.org` 链接会跳转到出版社网站,有的需要付费,可以用标题搜索免费版本。
