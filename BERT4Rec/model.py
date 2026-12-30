"""第 2 步:定义 BERT4Rec 模型。

和 SASRec 的结构几乎一样(建议对照 SASRec/model.py 看),区别在于训练方式:
    SASRec:   每个位置只能看前面,预测下一部电影
    BERT4Rec: 随机遮住几部电影(换成 [MASK]),每个位置能看前后所有电影,猜出被遮住的是哪部
              这就是 BERT 的 "完形填空"。预测时在序列末尾放一个 [MASK],猜它是哪部
"""
import torch
import torch.nn as nn

from data import MAX_LEN


class BERT4Rec(nn.Module):
    def __init__(self, num_movies, dim=64, num_layers=2, num_heads=2, dropout=0.2):
        super().__init__()
        self.mask_id = num_movies + 1  # [MASK] 的编号
        # 编号 0 是填充,num_movies + 1 是 [MASK],所以一共 num_movies + 2 个
        self.movie_embedding = nn.Embedding(num_movies + 2, dim, padding_idx=0)
        self.position_embedding = nn.Embedding(MAX_LEN, dim)
        # 从很小的随机数开始。默认的初始值太大,一开始的分数会大得离谱,训练很慢
        nn.init.normal_(self.movie_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(dim, num_heads, dim_feedforward=dim * 4, dropout=dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, sequence):
        """sequence:[B, MAX_LEN] 的电影编号,B 是 batch 大小。返回每个位置的输出 [B, MAX_LEN, dim]。"""
        position = torch.arange(sequence.shape[1])
        x = self.movie_embedding(sequence) + self.position_embedding(position)
        x = self.dropout(x)
        # 和 SASRec 不同:没有 "只能看前面" 的遮挡,只是不看填充位置
        x = self.transformer(x, src_key_padding_mask=sequence == 0)
        return self.norm(x)

    def score(self, output):
        """输出向量和所有电影的向量做点积,得到每部电影的分数:[..., dim] -> [..., 电影数 + 2]。"""
        return output @ self.movie_embedding.weight.T
