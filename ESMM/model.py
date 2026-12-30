"""第 2 步:定义 ESMM(Entire Space Multi-Task Model,全空间多任务模型)。

                         +-> CTR 塔 -> P(点击)          --+
    特征 -> Embedding ---+                                +--> 相乘 -> P(点击且购买)
                         +-> CVR 塔 -> P(购买 | 已点击) --+

要解决的问题:购买只发生在点击之后。如果只用点击过的样本训练 CVR 模型,
    1. 样本太少
    2. 线上要给所有曝光的商品打分,和训练时只见过 "点击过的" 不一致(样本选择偏差)

ESMM 的办法:P(点击且购买) = P(点击) * P(购买 | 已点击)
等号左边和 P(点击) 都能用全部曝光样本训练,CVR 塔就间接地在全部样本上学到了。
"""
import torch
import torch.nn as nn


def make_tower(input_dim):
    """一个塔:输出 0~1 之间的概率。"""
    return nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(),
                         nn.Linear(32, 1), nn.Sigmoid())


class ESMM(nn.Module):
    def __init__(self, feature_sizes, embed_dim=16):
        super().__init__()
        # 两个塔共用同一套 Embedding:点击样本多,能帮助样本少的购买任务
        self.embeddings = nn.ModuleList(
            [nn.Embedding(int(size), embed_dim) for size in feature_sizes])
        input_dim = len(feature_sizes) * embed_dim
        self.ctr_tower = make_tower(input_dim)
        self.cvr_tower = make_tower(input_dim)

    def forward(self, x):
        # 每个特征查 Embedding 表,然后拼接:[B, 特征数] -> [B, input_dim],B 是 batch 大小
        x = torch.cat([emb(x[:, i]) for i, emb in enumerate(self.embeddings)], dim=1)

        ctr = self.ctr_tower(x).squeeze(1)  # P(点击) [B]
        cvr = self.cvr_tower(x).squeeze(1)  # P(购买 | 已点击) [B]
        ctcvr = ctr * cvr                   # P(点击且购买) [B]
        return ctr, cvr, ctcvr
