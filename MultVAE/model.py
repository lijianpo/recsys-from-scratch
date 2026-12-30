"""第 2 步:定义 Mult-VAE(变分自编码器)召回模型。

    用户喜欢的电影(0/1)-> 编码器 -> 均值和方差 -> 随机采样出用户向量 -> 解码器 -> 每部电影的概率

自编码器:先把用户的喜好压缩成一个短向量,再还原回来。还原时,没看过但概率高的电影就是推荐结果。
"变分" 的意思:压缩成的不是一个固定的点,而是一个范围(均值 + 方差),训练时在范围内随机取点,不容易过拟合。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultVAE(nn.Module):
    def __init__(self, num_movies, hidden_dim=600, latent_dim=200):
        super().__init__()
        self.encoder = nn.Sequential(nn.Dropout(0.5), nn.Linear(num_movies, hidden_dim), nn.Tanh(),
                                     nn.Linear(hidden_dim, latent_dim * 2))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.Tanh(),
                                     nn.Linear(hidden_dim, num_movies))

    def forward(self, likes):
        """likes:[B, 电影数] 的 0/1 表格,B 是 batch 大小。返回每部电影的分数、均值、方差的对数。"""
        x = F.normalize(likes, dim=1)                             # 让看得多和看得少的用户输入大小相近
        mean, log_var = self.encoder(x).chunk(2, dim=1)           # 各 [B, 200]
        z = mean
        if self.training:                                         # 训练时加随机噪声,测试时直接用均值
            z = mean + torch.randn_like(mean) * torch.exp(log_var / 2)
        return self.decoder(z), mean, log_var                     # 分数:[B, 电影数]
