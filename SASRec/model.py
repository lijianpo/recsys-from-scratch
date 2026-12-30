"""第 2 步:定义 SASRec(Self-Attentive Sequential Recommendation)模型。

    观影序列 -> 电影向量 + 位置向量 -> Transformer(每个位置只能看前面)-> 每个位置的输出
    第 t 个位置的输出和所有电影的向量做点积,分数最高的就是预测的第 t+1 部电影

"只能看前面":预测第 t+1 部时只能用前 t 部的信息,不能偷看答案。
训练时一条序列的每个位置都在做预测,所以训练效率很高。
"""
import torch
import torch.nn as nn

from data import MAX_LEN


class SASRec(nn.Module):
    def __init__(self, num_movies, dim=64, num_layers=2, num_heads=2, dropout=0.2):
        super().__init__()
        # 编号 0 是填充,所以一共 num_movies + 1 个
        self.movie_embedding = nn.Embedding(num_movies + 1, dim, padding_idx=0)
        self.position_embedding = nn.Embedding(MAX_LEN, dim)
        # 从很小的随机数开始。默认的初始值太大,一开始的分数会大得离谱,训练很慢
        nn.init.normal_(self.movie_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(dim, num_heads, dim_feedforward=dim * 4, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        # 注意力遮挡:矩阵上三角为 True,表示第 i 个位置看不到 i 之后的位置
        causal_mask = torch.triu(torch.ones(MAX_LEN, MAX_LEN, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, sequence):
        """sequence:[B, MAX_LEN] 的电影编号,B 是 batch 大小。返回每个位置的输出 [B, MAX_LEN, dim]。"""
        position = torch.arange(sequence.shape[1])
        x = self.movie_embedding(sequence) + self.position_embedding(position)
        x = self.dropout(x) * (sequence > 0).unsqueeze(2)  # 填充位置清零
        x = self.transformer(x, mask=self.causal_mask)
        return self.norm(x)

    def score(self, output):
        """输出向量和所有电影的向量做点积,得到每部电影的分数:[..., dim] -> [..., 电影数 + 1]。"""
        return output @ self.movie_embedding.weight.T
