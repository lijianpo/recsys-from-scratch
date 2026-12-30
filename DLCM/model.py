"""第 2 步:定义重排模型 DLCM(Deep Listwise Context Model)。

    精排的列表 -> GRU 从最后一名读到第一名 -> 最终状态 s(整个列表的概括)
    每部电影的分数 = 它的 GRU 输出 和 s 的匹配程度

为什么倒着读:GRU 对最后读到的内容记得最清楚,而排在前面的电影最重要。
"""
import torch
import torch.nn as nn


class Pointwise(nn.Module):
    """对照:每部电影单独打分,不看列表里的其他电影。输入和训练方法都与重排模型相同。"""

    def __init__(self, input_dim, dim=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(input_dim, dim), nn.ReLU(),
                                 nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x):
        """x:[B, 20, 特征数]。返回每部电影的分数 [B, 20]。"""
        return self.mlp(x).squeeze(2)


class DLCM(nn.Module):
    def __init__(self, input_dim, dim=64):
        super().__init__()
        self.input = nn.Linear(input_dim, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.context = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, 1)

    def forward(self, x):
        """x:[B, 20, 特征数],按精排的顺序排列。返回每部电影的分数 [B, 20]。"""
        x = torch.relu(self.input(x))                      # [B, 20, dim]
        outputs, state = self.gru(x.flip(1))               # flip:把列表倒过来
        outputs = outputs.flip(1)                          # 再倒回原来的顺序 [B, 20, dim]
        context = torch.tanh(self.context(state[-1]))      # 整个列表的概括 [B, dim]
        # 每部电影和列表的概括逐位相乘,再变成一个分数
        return self.output(outputs * context.unsqueeze(1)).squeeze(2)
