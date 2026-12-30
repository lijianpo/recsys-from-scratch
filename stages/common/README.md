# 六阶段练习共享的代码

- [data.py](data.py) 读取 MovieLens，提供表格样本和整批推荐请求。只复用原来 DeepFM 的数据下载函数。
- [ranking.py](ranking.py) 训练二分类模型，保存验证损失最小的一轮。模型返回原始分数，计算概率时再做 sigmoid。
- [sequences.py](sequences.py) 在训练段内取滑动窗口，窗口最后一部是目标，之前的高分电影是输入。
- [__init__.py](__init__.py) 固定随机种子、限制 PyTorch CPU 线程数、保存和加载本地权重。

## 三种编号

电影的原始 ID 有空缺。程序内部统一用电影表行号，范围为 0 到 3,882。历史序列左边的填充值是 -1。YoutubeDNN 和 HSTU 查 Embedding 时整体加 1，把第 0 行留给填充。接口接收并返回原始 ID。

## 两类输入

`data.examples(data.train)` 返回六个类别特征组成的矩阵和二分类标签。输入一行代表一次评分。

`data.queries("test")` 返回用户行号、历史矩阵、已评电影掩码和目标电影。输入一行代表一位用户的一次推荐请求。模型只读取前三项。验证时历史仅含训练段，测试时可以追加验证段。详见 [实验设定](../README.md)。
