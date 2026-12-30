"""第 2 步:定义 GBDT + LR 模型(Facebook 2014 年提出)。

    数值特征 -> 100 棵树 -> 每棵树落在哪个叶子(100 个类别特征)--+
                                                               +--> LR -> 分数
    原始类别特征(user_id、movie_id ...)-----------------------+

核心思想:LR 只会加权求和,特征组合要靠人工设计。
一棵树从根走到叶子,经过了一串判断,例如 "用户喜欢率 > 0.6 且 电影喜欢率 > 0.7"。
所以 "落在第几个叶子" 本身就是一个自动找到的组合特征,交给 LR 正合适。
"""
import lightgbm as lgb
import torch
import torch.nn as nn

NUM_TREES = 100
NUM_LEAVES = 16


def train_gbdt(x, y):
    """训练树模型。x:[样本数, 数值特征数]。"""
    params = {"objective": "binary", "num_leaves": NUM_LEAVES, "learning_rate": 0.1,
              "verbose": -1, "seed": 42}
    return lgb.train(params, lgb.Dataset(x, y), num_boost_round=NUM_TREES)


def leaf_index(gbdt, x):
    """每条样本在每棵树中落在第几个叶子:[样本数, 树的数量],取值 0~15。"""
    return torch.tensor(gbdt.predict(x, pred_leaf=True), dtype=torch.long)


class LR(nn.Module):
    """逻辑回归:每个特征取值一个权重,加起来。输入是原始类别特征和叶子编号。"""

    def __init__(self, feature_sizes):
        super().__init__()
        self.weights = nn.ModuleList([nn.Embedding(size, 1) for size in feature_sizes])
        for table in self.weights:
            nn.init.zeros_(table.weight)  # 权重从 0 开始学
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        w = torch.cat([table(x[:, i]) for i, table in enumerate(self.weights)], dim=1)
        # 注意这里还没有做 sigmoid,值不是概率
        return w.sum(dim=1) + self.bias  # [B]
