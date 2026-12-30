"""第 2 步:定义 LR(Logistic Regression,逻辑回归)模型。

    分数 = 偏置 + 用户的权重 + 性别的权重 + ... + 电影的权重 + 类型的权重

每个特征取值对应一个权重,把样本命中的权重加起来就是分数。
它是最简单的精排模型,也是后面所有模型的起点。
缺点:特征之间互不影响,学不到 "女性 + 动画片" 这样的组合。
"""
import torch
import torch.nn as nn


class LR(nn.Module):
    def __init__(self, feature_sizes):
        super().__init__()
        # 用输出维度为 1 的 Embedding 当权重表:输入编号,查出对应的权重
        self.weights = nn.ModuleList([nn.Embedding(size, 1) for size in feature_sizes])
        for table in self.weights:
            nn.init.zeros_(table.weight)  # 权重从 0 开始学
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # 查出每个特征的权重:[B, 特征数],B 是 batch 大小
        w = torch.cat([table(x[:, i]) for i, table in enumerate(self.weights)], dim=1)
        # 求和得到分数 [B]。注意这里还没有做 sigmoid,值不是概率
        return w.sum(dim=1) + self.bias
