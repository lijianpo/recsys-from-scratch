"""第 2 步:定义重排模型 Seq2Slate。

像写句子一样,一部一部地生成列表:
    编码器:GRU 读一遍全部候选
    解码器:每一步根据 "已经选了什么",从剩下的候选中指出下一部(指针网络)

和 PRM 的区别:PRM 一次给所有电影打好分;这里每选一部,剩下的电影都会重新打分。
"""
import torch
import torch.nn as nn


class Pointwise(nn.Module):
    """对照:每部电影单独打分,不看列表里的其他电影。输入和训练方法都与重排模型相同。"""

    def __init__(self, input_dim, dim=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(input_dim, dim), nn.ReLU(),
                                 nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x):
        """x:[B, 20, 特征数]。返回每部电影的分数 [B, 20]。"""
        return self.mlp(x).squeeze(2)


class Seq2Slate(nn.Module):
    def __init__(self, input_dim, dim=64):
        super().__init__()
        self.input = nn.Linear(input_dim, dim)
        self.encoder = nn.GRU(dim, dim, batch_first=True)
        self.decoder = nn.GRUCell(dim, dim)
        self.start = nn.Parameter(torch.zeros(dim))   # 还没选电影时,解码器的输入
        # 指针:计算解码器的状态和每个候选的匹配程度
        self.candidate_layer = nn.Linear(dim, dim)
        self.state_layer = nn.Linear(dim, dim)
        self.pointer = nn.Linear(dim, 1)

    def forward(self, x, sample=False):
        """x:[B, 20, 特征数]。返回选择的顺序 order 和每一步的打分 step_scores。

        order:[B, 20],第 t 列是第 t 步选中的候选的位置
        step_scores:[B, 20, 20],第 t 行是第 t 步给每个候选的分数,选过的是一个很小的数
        sample=True 时按概率抽样(训练用),False 时选分数最高的(测试用)
        """
        batch, n, _ = x.shape
        lists = torch.arange(batch)
        x = torch.relu(self.input(x))                       # [B, 20, dim]
        candidates, state = self.encoder(x)                 # [B, 20, dim],[1, B, dim]
        candidates, state = self.candidate_layer(candidates), state[0]

        selected = torch.zeros(batch, n, dtype=torch.bool)
        last = self.start.expand(batch, -1)                 # 上一步选中的电影 [B, dim]
        order, step_scores = [], []
        for _ in range(n):
            state = self.decoder(last, state)               # 记住已经选了什么 [B, dim]
            match = torch.tanh(candidates + self.state_layer(state).unsqueeze(1))
            score = self.pointer(match).squeeze(2)          # [B, 20]
            score = score.masked_fill(selected, -1e9)       # 选过的不能再选
            if sample:
                choice = torch.multinomial(score.softmax(dim=1), 1).squeeze(1)
            else:
                choice = score.argmax(dim=1)                # [B]
            order.append(choice)
            step_scores.append(score)
            selected = selected.clone()                     # 复制一份再改,否则反向传播会出错
            selected[lists, choice] = True
            last = x[lists, choice]
        return torch.stack(order, dim=1), torch.stack(step_scores, dim=1)
