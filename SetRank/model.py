"""第 2 步:定义重排模型 SetRank。

    电影特征 -> 自注意力(没有位置向量)-> 每部电影的分数

把候选看成一个 "集合" 而不是 "序列":不管按什么顺序输入,每部电影的分数都不变。
好处是不会照抄精排的顺序,精排排错了也不受影响。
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


class AttentionBlock(nn.Module):
    """论文中的 MSAB(Multi-head Self-Attention Block):自注意力 + 全连接,都带残差。"""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        # query、key、value 都是 x:每部电影去看列表中的所有电影
        x = self.norm1(x + self.attention(x, x, x, need_weights=False)[0])  # [B, 20, dim]
        return self.norm2(x + self.feed_forward(x))                         # [B, 20, dim]


class SetRank(nn.Module):
    def __init__(self, input_dim, dim=64, num_layers=2, num_heads=2):
        super().__init__()
        self.input = nn.Linear(input_dim, dim)
        self.blocks = nn.Sequential(*[AttentionBlock(dim, num_heads) for _ in range(num_layers)])
        self.output = nn.Linear(dim, 1)

    def forward(self, x):
        """x:[B, 20, 特征数],顺序任意。返回每部电影的分数 [B, 20]。"""
        x = self.input(x)          # 注意:没有加位置向量 [B, 20, dim]
        x = self.blocks(x)         # [B, 20, dim]
        return self.output(x).squeeze(2)
