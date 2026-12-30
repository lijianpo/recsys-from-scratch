"""准备工作:一个简单的精排模型。重排需要先有精排的结果。

    特征编号 -> Embedding -> 多层网络 -> 隐藏向量 -> 分数

精排一次只看一部电影,不知道列表里还有什么。这正是重排要补上的。
"""
import torch
import torch.nn as nn

EPOCHS = 3
BATCH_SIZE = 2048
LEARNING_RATE = 0.001


class Ranker(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16, hidden_dim=32):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(size, embed_dim) for size in feature_sizes])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.01)  # 从很小的随机数开始,训练更稳定
        self.mlp = nn.Sequential(nn.Linear(len(feature_sizes) * embed_dim, 64), nn.ReLU(),
                                 nn.Linear(64, hidden_dim), nn.ReLU())
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """x:[B, 特征数]。返回分数 [B] 和隐藏向量 [B, hidden_dim]。"""
        v = torch.cat([table(x[:, i]) for i, table in enumerate(self.tables)], dim=1)
        hidden = self.mlp(v)
        return self.output(hidden).squeeze(1), hidden


def train_ranker(x, like, feature_sizes):
    """训练精排模型:预测用户是否喜欢一部电影。"""
    torch.manual_seed(42)
    model = Ranker(feature_sizes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0
        batches = torch.randperm(len(x)).split(BATCH_SIZE)
        for index in batches:
            score, _ = model(x[index])
            loss = loss_fn(score, like[index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()
        print(f"精排模型 第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}", flush=True)
    return model
