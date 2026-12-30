"""第 2 步:定义多层神经网络(也叫 MLP,多层感知机)。

    用户 id、性别、年龄、职业、电影 id、年份 -> Embedding --+
                                                          +--> 拼接 -> 256 -> 128 -> 64 -> 分数
    电影类型(可以有多个)-> 各类型向量的平均 ------------+

每一层全连接都由三部分组成:
    Linear:  加权求和
    ReLU:    把负数变成 0。没有它,多层网络就等于一层
    Dropout: 训练时随机关掉 20% 的神经元,防止死记硬背(过拟合)
"""
import torch
import torch.nn as nn


class NN(nn.Module):
    def __init__(self, feature_sizes, num_genres, embed_dim=32,
                 hidden_dims=(256, 128, 64), dropout=0.2):
        super().__init__()
        # 每个类别特征一张 Embedding 表,把编号变成向量
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, embed_dim) for size in feature_sizes])
        for table in self.embeddings:
            nn.init.normal_(table.weight, std=0.01)  # 从很小的随机数开始,训练更稳定
        # 每个电影类型一个向量
        self.genre_layer = nn.Linear(num_genres, embed_dim, bias=False)

        # 多层全连接网络。想加深网络,只需要修改 hidden_dims
        layers = []
        input_dim = (len(feature_sizes) + 1) * embed_dim
        for hidden_dim in hidden_dims:
            layers += [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, genres):
        # 1. 每个特征查 Embedding 表:得到 6 个 [B, embed_dim],B 是 batch 大小
        vectors = [table(x[:, i]) for i, table in enumerate(self.embeddings)]

        # 2. 电影类型:除以类型个数,得到各类型向量的平均 [B, embed_dim]
        vectors.append(self.genre_layer(genres / genres.sum(dim=1, keepdim=True)))

        # 3. 拼接后送入多层网络。注意这里还没有做 sigmoid,值不是概率
        return self.mlp(torch.cat(vectors, dim=1)).squeeze(1)  # [B]
