"""第 2 步:定义 M2M(Multi-scenario Multi-task Meta learning,多场景多任务元学习)模型。

    特征 -> Embedding -> 4 个专家 -> 元注意力(专家怎么组合)-> 元塔(怎么打分)-> 分数
                                          ^                      ^
    场景、用户 -> 元单元:生成网络的权重 --+----------------------+

核心思想:普通网络的权重训练完就固定了。
M2M 的 "元单元"(Meta Unit)根据场景信息现场生成一套权重,场景不同,网络就不同。
这样不需要给每个场景都准备一个塔;场景很多、有的场景数据很少时特别合适。
"""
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


class MetaUnit(nn.Module):
    """元单元:根据场景信息生成一个全连接层的权重,再用这个层处理输入。"""

    def __init__(self, context_dim, dim):
        super().__init__()
        self.dim = dim
        self.make_weight = nn.Linear(context_dim, dim * dim)
        self.make_bias = nn.Linear(context_dim, dim)

    def forward(self, x, context):
        # x:[B, N, dim],N 是每条样本要处理的向量个数;context:[B, context_dim]
        weight = self.make_weight(context).view(-1, self.dim, self.dim)  # 每条样本一个矩阵 [B, dim, dim]
        bias = self.make_bias(context).unsqueeze(1)                      # [B, 1, dim]
        return torch.bmm(x, weight) + bias                               # [B, N, dim]


class M2M(nn.Module):
    def __init__(self, feature_sizes, num_tasks=2, num_experts=4, embed_dim=16, dim=32):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        input_dim = len(feature_sizes) * embed_dim
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, dim), nn.ReLU())
             for _ in range(num_experts)])
        self.task_vectors = nn.Parameter(torch.randn(num_tasks, dim) * 0.1)  # 每个任务一个向量

        # 场景信息 = 场景向量 + 用户的 4 个特征向量
        self.context = nn.Sequential(nn.Linear(embed_dim * 5, dim), nn.ReLU())
        self.attention_input = nn.Linear(dim * 2, dim)
        self.attention_meta = MetaUnit(dim, dim)
        self.attention_output = nn.Linear(dim, 1, bias=False)
        self.tower_meta = MetaUnit(dim, dim)
        self.outputs = nn.ModuleList([nn.Linear(dim, 1) for _ in range(num_tasks)])

    def forward(self, x):
        e = self.embedding(x)                                                # [B, input_dim]
        D = self.embed_dim
        context = self.context(torch.cat([e[:, :4 * D], e[:, -D:]], dim=1))  # 场景信息 [B, dim]
        experts = torch.stack([expert(e) for expert in self.experts], dim=1)  # [B, 4, dim]

        scores = []
        for task_vector, output in zip(self.task_vectors, self.outputs):
            # 1. 元注意力:根据任务和场景,决定每个专家的权重
            task = task_vector.expand_as(experts)                            # [B, 4, dim]
            h = self.attention_input(torch.cat([experts, task], dim=2))      # [B, 4, dim]
            h = nn.functional.leaky_relu(self.attention_meta(h, context))
            weight = torch.softmax(self.attention_output(h), dim=1)          # [B, 4, 1]
            h = (weight * experts).sum(dim=1, keepdim=True)                  # [B, 1, dim]

            # 2. 元塔:用生成的权重处理,再加上输入本身(残差)
            h = nn.functional.leaky_relu(self.tower_meta(h, context) + h)    # [B, 1, dim]
            scores.append(output(h.squeeze(1)))
        return torch.cat(scores, dim=1)  # [B, 任务数]。注意这里还没有做 sigmoid,值不是概率
