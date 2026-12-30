"""第 2 步:定义 AITM(Adaptive Information Transfer Multi-task,自适应信息迁移)模型。

    特征 -> Embedding --+-> 塔 1(点击)-> q1 -----------------> 点击的分数
                        |                  |
                        |               信息迁移
                        |                  v
                        +-> 塔 2(购买)-> q2 -> 注意力融合 ----> 购买的分数

核心思想:用户行为有先后顺序,例如 "曝光 -> 点击 -> 购买",后面的步骤样本越来越少。
AITM 把前一步学到的信息传给后一步,并用注意力决定传多少。
另外,购买必须先点击,所以 "购买的概率" 不应该大于 "点击的概率",
训练时如果违反了这个规律,就加上惩罚(见 train.py)。
"""
import math

import torch
import torch.nn as nn


class FeatureEmbedding(nn.Module):
    """每个特征一张 Embedding 表,查表后拼接成一个长向量。"""

    def __init__(self, feature_sizes, embed_dim):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(int(size), embed_dim) for size in feature_sizes])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.01)  # 从很小的随机数开始,训练更稳定

    def forward(self, x):
        # [B, 特征数] -> [B, 特征数 * embed_dim],B 是 batch 大小
        return torch.cat([table(x[:, i]) for i, table in enumerate(self.tables)], dim=1)


def make_tower(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(),
                         nn.Linear(64, output_dim), nn.ReLU())


class InformationTransfer(nn.Module):
    """AIT 模块:用自注意力融合 "上一步传来的信息" 和 "这一步自己的信息"。"""

    def __init__(self, dim):
        super().__init__()
        self.transfer = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())  # 决定从上一步传什么
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)

    def forward(self, previous, current):
        # 把两份信息看成长度为 2 的序列
        x = torch.stack([self.transfer(previous), current], dim=1)               # [B, 2, dim]
        score = (self.query(x) * self.key(x)).sum(dim=2) / math.sqrt(x.shape[2])  # [B, 2]
        weight = torch.softmax(score, dim=1)                                     # 两份信息各占多少
        return (weight.unsqueeze(2) * self.value(x)).sum(dim=1)                  # [B, dim]


class AITM(nn.Module):
    def __init__(self, feature_sizes, num_tasks=2, embed_dim=16, tower_dim=32):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        input_dim = len(feature_sizes) * embed_dim
        self.towers = nn.ModuleList([make_tower(input_dim, tower_dim) for _ in range(num_tasks)])
        # 第 2 个任务开始才有 "上一步"
        self.transfers = nn.ModuleList([InformationTransfer(tower_dim) for _ in range(num_tasks - 1)])
        self.outputs = nn.ModuleList([nn.Linear(tower_dim, 1) for _ in range(num_tasks)])

    def forward(self, x):
        x = self.embedding(x)                             # [B, input_dim]
        h = self.towers[0](x)                             # 第一步没有上一步 [B, tower_dim]
        scores = [self.outputs[0](h)]
        for tower, transfer, output in zip(self.towers[1:], self.transfers, self.outputs[1:]):
            h = transfer(previous=h, current=tower(x))    # 融合上一步和这一步 [B, tower_dim]
            scores.append(output(h))
        return torch.cat(scores, dim=1)  # [B, 任务数]。注意这里还没有做 sigmoid,值不是概率
