"""第 2 步:定义 HiNet(Hierarchical information extraction Network,层次化信息提取)模型。

    特征 -> Embedding -> 场景提取层 -> 任务提取层 -> 每个任务一个塔 -> 分数

    场景提取层(处理多场景),拼接三份信息:
        共享专家的输出        所有场景的共性
        当前场景专家的输出    这个场景的特性
        其他场景专家的输出    用注意力决定从别的场景借鉴多少
    任务提取层(处理多任务):和 PLE 的提取层相同,共享专家 + 任务专属专家 + 门控

核心思想:场景和任务是两个层次的问题,分两层依次处理,而不是混在一起。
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


def make_experts(input_dim, expert_dim, num_experts):
    return nn.ModuleList([nn.Sequential(nn.Linear(input_dim, expert_dim), nn.ReLU())
                          for _ in range(num_experts)])


class ScenarioLayer(nn.Module):
    """场景提取层。"""

    def __init__(self, input_dim, expert_dim, num_domains, embed_dim):
        super().__init__()
        self.shared_expert = make_experts(input_dim, expert_dim, 1)[0]
        self.domain_experts = make_experts(input_dim, expert_dim, num_domains)  # 每个场景一个
        # 根据当前场景的向量,决定从每个场景借鉴多少
        self.attention = nn.Linear(embed_dim, num_domains)

    def forward(self, x, domain, domain_vec):
        # domain:[B],场景编号;domain_vec:[B, embed_dim],场景向量
        shared = self.shared_expert(x)                                            # [B, E]
        experts = torch.stack([expert(x) for expert in self.domain_experts], dim=1)  # [B, 场景数, E]
        own = experts[torch.arange(len(x)), domain]                               # 自己场景的专家 [B, E]

        # 其他场景:把自己的分数设成很小的数,softmax 之后权重就是 0
        is_own = nn.functional.one_hot(domain, len(self.domain_experts)).bool()   # [B, 场景数]
        weight = torch.softmax(self.attention(domain_vec).masked_fill(is_own, -1e9), dim=1)
        others = (weight.unsqueeze(2) * experts).sum(dim=1)                       # [B, E]
        return torch.cat([shared, own, others], dim=1)                            # [B, 3E]


class TaskLayer(nn.Module):
    """任务提取层:每个任务用门控组合 "自己的专家 + 共享专家"。"""

    def __init__(self, input_dim, expert_dim, num_tasks, gate_dim, num_experts=2):
        super().__init__()
        self.shared_experts = make_experts(input_dim, expert_dim, num_experts)
        self.task_experts = nn.ModuleList(
            [make_experts(input_dim, expert_dim, num_experts) for _ in range(num_tasks)])
        self.gates = nn.ModuleList(
            [nn.Sequential(nn.Linear(gate_dim, num_experts * 2), nn.Softmax(dim=1))
             for _ in range(num_tasks)])

    def forward(self, x, gate_input):
        shared = [expert(x) for expert in self.shared_experts]
        outputs = []
        for experts, gate in zip(self.task_experts, self.gates):
            all_out = torch.stack([expert(x) for expert in experts] + shared, dim=1)  # [B, 4, E]
            outputs.append((gate(gate_input).unsqueeze(2) * all_out).sum(dim=1))      # [B, E]
        return outputs  # 每个任务一个


class HiNet(nn.Module):
    def __init__(self, feature_sizes, num_tasks=2, num_domains=4, embed_dim=16, expert_dim=64):
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        dim = len(feature_sizes) * embed_dim
        self.scenario_layer = ScenarioLayer(dim, expert_dim, num_domains, embed_dim)
        self.task_layer = TaskLayer(expert_dim * 3, expert_dim, num_tasks, gate_dim=dim)
        self.towers = nn.ModuleList(
            [nn.Sequential(nn.Linear(expert_dim, 32), nn.ReLU(), nn.Linear(32, 1))
             for _ in range(num_tasks)])

    def forward(self, x):
        domain = x[:, -1]                       # 最后一个特征是场景编号 [B]
        e = self.embedding(x)                   # [B, dim]
        domain_vec = e[:, -self.embed_dim:]     # 场景向量 [B, embed_dim]
        h = self.scenario_layer(e, domain, domain_vec)   # [B, 3E]
        task_inputs = self.task_layer(h, gate_input=e)   # 每个任务 [B, E]
        # 返回 [B, 任务数]。注意这里还没有做 sigmoid,值不是概率
        return torch.cat([tower(t) for tower, t in zip(self.towers, task_inputs)], dim=1)
