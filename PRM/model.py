"""第 2 步:定义重排模型 PRM(Personalized Re-ranking Model)。

    电影特征 + 精排的隐藏向量(个性化信息)-> 加上位置向量 -> Transformer -> 每部电影的分数

自注意力让列表中的每部电影都能直接看到其他所有电影,例如 "前面已经有两部动作片了"。
位置向量告诉模型精排的顺序,这样才知道谁在谁的前面。
"""
import torch
import torch.nn as nn

from data import LIST_SIZE


class Pointwise(nn.Module):
    """对照:每部电影单独打分,不看列表里的其他电影。输入和训练方法都与重排模型相同。"""

    def __init__(self, input_dim, dim=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(input_dim, dim), nn.ReLU(),
                                 nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x):
        """x:[B, 20, 特征数]。返回每部电影的分数 [B, 20]。"""
        return self.mlp(x).squeeze(2)


class PRM(nn.Module):
    def __init__(self, input_dim, dim=64, num_layers=2, num_heads=2, dropout=0.1):
        super().__init__()
        self.input = nn.Linear(input_dim, dim)
        self.position = nn.Parameter(torch.randn(LIST_SIZE, dim) * 0.02)  # 从很小的随机数开始
        layer = nn.TransformerEncoderLayer(dim, num_heads, dim_feedforward=dim * 2,
                                           dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.output = nn.Linear(dim, 1)

    def forward(self, x):
        """x:[B, 20, 特征数],按精排的顺序排列。返回每部电影的分数 [B, 20]。"""
        x = self.input(x) + self.position      # [B, 20, dim]
        x = self.transformer(x)                # 每部电影都融合了其他电影的信息 [B, 20, dim]
        return self.output(x).squeeze(2)
