"""第 2 步:定义 MMOE 模型。

MMOE = Multi-gate Mixture-of-Experts(多门控混合专家网络)

    特征 -> Embedding -> x
    x -> 专家 1, 专家 2, ... 专家 N          (所有任务共享)
    x -> 门控 k -> N 个权重(和为 1)         (每个任务一个门控)
    任务 k 的输入 = 用门控 k 的权重,对 N 个专家的输出加权求和
    任务 k 的输入 -> 塔 k -> 任务 k 的预测    (每个任务一个塔)
"""
import torch
import torch.nn as nn


class MMOE(nn.Module):
    def __init__(self, feature_sizes, num_tasks=2, num_experts=4,
                 embed_dim=16, expert_dim=64, tower_dim=32):
        super().__init__()

        # Embedding:每个类别特征一张表,把编号变成向量
        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(size), embed_dim) for size in feature_sizes])
        input_dim = len(feature_sizes) * embed_dim

        # 专家:所有任务共享
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(input_dim, expert_dim), nn.ReLU())
             for _ in range(num_experts)])

        # 门控:每个任务一个,输出每个专家的权重
        self.gates = nn.ModuleList(
            [nn.Sequential(nn.Linear(input_dim, num_experts), nn.Softmax(dim=1))
             for _ in range(num_tasks)])

        # 塔:每个任务一个,输出该任务的预测值
        self.towers = nn.ModuleList(
            [nn.Sequential(nn.Linear(expert_dim, tower_dim), nn.ReLU(),
                           nn.Linear(tower_dim, 1))
             for _ in range(num_tasks)])

    def forward(self, x):
        # 下面注释里的 B 表示 batch 大小
        # 1. 每个特征查 Embedding 表,然后拼接:[B, 特征数] -> [B, input_dim]
        x = torch.cat([emb(x[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)

        # 2. 计算所有专家的输出:[B, 专家数, expert_dim]
        expert_out = torch.stack([expert(x) for expert in self.experts], dim=1)

        # 3. 每个任务用自己的门控组合专家,再送入自己的塔
        outputs = []
        for gate, tower in zip(self.gates, self.towers):
            weight = gate(x).unsqueeze(2)                # [B, 专家数, 1]
            task_input = (weight * expert_out).sum(dim=1)  # [B, expert_dim]
            outputs.append(tower(task_input))            # [B, 1]

        # 返回 [B, 任务数]。注意这里还没有做 sigmoid,值不是概率
        return torch.cat(outputs, dim=1)
