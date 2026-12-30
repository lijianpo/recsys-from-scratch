"""第 2 步:定义 PLE(Progressive Layered Extraction,渐进式分层提取)模型。

    特征 -> Embedding -> 提取层 1 -> 提取层 2 -> 每个任务一个塔 -> 预测

    每个提取层里有三组专家:
        任务 1 的专家    共享专家    任务 2 的专家
    任务 1 的门控只组合 "任务 1 的专家 + 共享专家",任务 2 同理。

和 MMOE 的区别:
    MMOE 的专家全部共享,任务之间可能互相干扰。
    PLE 给每个任务留了专属专家,别的任务影响不到它;并且可以叠加多层。
"""
import torch
import torch.nn as nn


def make_experts(input_dim, expert_dim, num_experts):
    return nn.ModuleList([nn.Sequential(nn.Linear(input_dim, expert_dim), nn.ReLU())
                          for _ in range(num_experts)])


def make_gate(input_dim, num_experts):
    """门控:输出每个专家的权重,和为 1。"""
    return nn.Sequential(nn.Linear(input_dim, num_experts), nn.Softmax(dim=1))


def combine(gate, gate_input, expert_outputs):
    """用门控的权重,对专家的输出加权求和。"""
    experts = torch.stack(expert_outputs, dim=1)  # [B, 专家数, expert_dim]
    weight = gate(gate_input).unsqueeze(2)        # [B, 专家数, 1]
    return (weight * experts).sum(dim=1)          # [B, expert_dim]


class ExtractionLayer(nn.Module):
    """一个提取层。num_experts 是每组专家的数量。"""

    def __init__(self, input_dim, expert_dim, num_tasks, num_experts):
        super().__init__()
        self.shared_experts = make_experts(input_dim, expert_dim, num_experts)
        self.task_experts = nn.ModuleList(
            [make_experts(input_dim, expert_dim, num_experts) for _ in range(num_tasks)])
        # 任务门控:只能看到自己的专家和共享专家
        self.task_gates = nn.ModuleList(
            [make_gate(input_dim, num_experts * 2) for _ in range(num_tasks)])
        # 共享门控:能看到所有专家
        self.shared_gate = make_gate(input_dim, num_experts * (num_tasks + 1))

    def forward(self, task_inputs, shared_input):
        # 1. 计算所有专家的输出
        shared_out = [expert(shared_input) for expert in self.shared_experts]
        task_out = [[expert(x) for expert in experts]
                    for x, experts in zip(task_inputs, self.task_experts)]

        # 2. 每个任务:组合自己的专家和共享专家
        new_task_inputs = [combine(gate, x, own + shared_out)
                           for gate, x, own in zip(self.task_gates, task_inputs, task_out)]

        # 3. 共享部分:组合所有专家(最后一层的这个结果不会被用到)
        all_out = sum(task_out, []) + shared_out  # 把几个列表连成一个
        new_shared_input = combine(self.shared_gate, shared_input, all_out)
        return new_task_inputs, new_shared_input


class PLE(nn.Module):
    def __init__(self, feature_sizes, num_tasks=2, num_experts=2, num_layers=2,
                 embed_dim=16, expert_dim=64, tower_dim=32):
        super().__init__()
        self.num_tasks = num_tasks
        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(size), embed_dim) for size in feature_sizes])

        self.layers = nn.ModuleList()
        input_dim = len(feature_sizes) * embed_dim
        for _ in range(num_layers):
            self.layers.append(ExtractionLayer(input_dim, expert_dim, num_tasks, num_experts))
            input_dim = expert_dim  # 下一层的输入是这一层的输出

        # 塔:每个任务一个,输出该任务的预测值
        self.towers = nn.ModuleList(
            [nn.Sequential(nn.Linear(expert_dim, tower_dim), nn.ReLU(),
                           nn.Linear(tower_dim, 1))
             for _ in range(num_tasks)])

    def forward(self, x):
        # 1. 每个特征查 Embedding 表,然后拼接:[B, 特征数] -> [B, input_dim]
        x = torch.cat([emb(x[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)

        # 2. 依次通过每个提取层。最开始,所有任务和共享部分的输入都是 x
        task_inputs, shared_input = [x] * self.num_tasks, x
        for layer in self.layers:
            task_inputs, shared_input = layer(task_inputs, shared_input)

        # 3. 每个任务送入自己的塔,返回 [B, 任务数]。注意这里还没有做 sigmoid,值不是概率
        return torch.cat([tower(t) for tower, t in zip(self.towers, task_inputs)], dim=1)
