"""第 2 步:定义 GLocal-K 模型。

核心是一个自编码器:输入一部电影的评分向量(6040 个用户的评分,大多是 0),
压缩成 500 维,再还原成 6040 维。还原出的值就是对空格子的评分预测。

    第一阶段 预训练:全连接层的权重乘上 "局部核",让很多连接断开,权重更稀疏
    第二阶段 微调:  先用 "全局核" 对整个评分矩阵做一次卷积,再输入自编码器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class KernelLinear(nn.Module):
    """带局部核的全连接层:真正使用的权重 = 普通权重 W * 核矩阵 K(对应位置相乘)。

    每个输入神经元 i 有一个 5 维向量 u_i,每个输出神经元 j 有一个 5 维向量 v_j。
    K_ij = max(0, 1 - |u_i - v_j| 的平方):
        两个向量离得近,K 接近 1,连接保留
        离得远,K 等于 0,连接断开
    这样模型能自己学出哪些连接有用。
    """

    def __init__(self, input_dim, output_dim, kernel_dim=5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        nn.init.xavier_uniform_(self.weight)
        # 开始时 u、v 都很接近 0,所以 K 接近 1,所有连接都保留
        self.u = nn.Parameter(torch.randn(input_dim, kernel_dim) * 1e-3)
        self.v = nn.Parameter(torch.randn(output_dim, kernel_dim) * 1e-3)
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def kernel(self):
        distance = ((self.u.unsqueeze(1) - self.v.unsqueeze(0)) ** 2).sum(dim=2)  # [输入, 输出]
        return torch.relu(1 - distance)  # relu(x) 就是 max(0, x)

    def forward(self, x):
        return x @ (self.weight * self.kernel()) + self.bias


class AutoEncoder(nn.Module):
    """自编码器:6040 -> 500 -> 500 -> 6040。"""

    def __init__(self, num_users, hidden_dim=500):
        super().__init__()
        self.layers = nn.ModuleList([
            KernelLinear(num_users, hidden_dim),
            KernelLinear(hidden_dim, hidden_dim),
            KernelLinear(hidden_dim, num_users),
        ])

    def forward(self, x):
        # x:[电影数, 用户数]
        x = torch.sigmoid(self.layers[0](x))
        x = torch.sigmoid(self.layers[1](x))
        return self.layers[2](x)  # 最后一层不加激活函数,直接输出评分

    def regularization(self, lambda_weight, lambda_kernel):
        """正则项:惩罚太大的权重和核矩阵,防止过拟合。"""
        total = 0
        for layer in self.layers:
            total = total + lambda_weight / 2 * (layer.weight ** 2).sum()
            total = total + lambda_kernel / 2 * (layer.kernel() ** 2).sum()
        return total


class GlobalKernel(nn.Module):
    """全局核:根据每部电影的平均预测评分,组合出一个 3x3 的卷积核。"""

    def __init__(self, num_movies, size=3, scale=1.0):
        super().__init__()
        self.size = size
        self.scale = scale
        # 每部电影一个候选卷积核(9 个数)
        self.kernels = nn.Parameter(torch.randn(num_movies, size * size) * 0.1)

    def forward(self, prediction, ratings):
        # 1. 每部电影的平均预测评分(平均池化):[电影数]
        mean = prediction.mean(dim=1)
        # 2. 用平均评分对候选卷积核加权求和,得到一个 3x3 的卷积核
        kernel = (mean @ self.kernels * self.scale).view(1, 1, self.size, self.size)
        # 3. 用它对整个评分矩阵做卷积。conv2d 需要 [1, 1, 高, 宽] 的形状
        out = F.conv2d(ratings[None, None], kernel, padding=self.size // 2)
        return torch.relu(out[0, 0])  # [电影数, 用户数]


class GLocalK(nn.Module):
    def __init__(self, num_movies, num_users):
        super().__init__()
        self.autoencoder = AutoEncoder(num_users)
        self.global_kernel = GlobalKernel(num_movies)

    def pretrain_forward(self, ratings):
        """预训练:直接把评分矩阵输入自编码器。"""
        return self.autoencoder(ratings)

    def forward(self, ratings):
        """微调和预测:先用全局核做卷积,再输入自编码器。"""
        with torch.no_grad():  # 平均评分只用来组合卷积核,为了简单,不让梯度从这里传回去
            prediction = self.autoencoder(ratings)
        return self.autoencoder(self.global_kernel(prediction, ratings))
