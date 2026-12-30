# EDCN 精排入门示例(PyTorch + MovieLens-1M)

DCN 的改进:让交叉网络和深度网络在每一层都交流信息。

## 运行

```bash
source ~/venvs/torch/bin/activate   # 进入公共虚拟环境
python train.py                     # 训练,保存模型到 edcn.pt
python test.py                      # 在测试集上评估,并展示几条预测
```

数据集放在上一级的公共目录 `../data/`,不存在时会自动下载。
代码按 `data.py` -> `model.py` -> `train.py` -> `test.py` 的顺序阅读,重点看 `model.py`。

## 核心思想

```
         +-> 门控 -> 交叉层 ----+               +-> 门控 -> ...
输入 ----+                      +--> 桥接(相乘)+
         +-> 门控 -> 全连接层 --+               +-> 门控 -> ...
```

- DCN 的两个网络各算各的,最后才拼在一起。
- **桥接**:每层结束后把两边的结果逐位相乘,作为下一层的共同输入。没有额外参数。
- **调节**:每个网络给每个特征一个权重,让两个网络关注不同的特征。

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
| **EDCN** | **0.8098** |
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

- 桥接使用逐位相乘。论文还比较了相加、拼接和注意力。
- 门控的 softmax 没有使用论文中的温度系数。
- 随机切分数据。真实推荐系统通常按时间切分,用过去预测未来。
- 每部电影只用第一个类型。

## 论文

- [Enhancing Explicit and Implicit Feature Interactions via Information Sharing for Parallel Deep CTR Models](https://doi.org/10.1145/3459637.3481915)

`doi.org` 链接会跳转到出版社网站,有的需要付费,可以用标题搜索免费版本。
