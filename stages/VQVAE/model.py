"""用一个整数代表连续向量。前向查码本，反向时把梯度传给编码器。"""

import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F


class Codebook(nn.Module):
    def __init__(self, size=32, dim=16):
        super().__init__()
        self.vectors = nn.Parameter(torch.randn(size, dim))

    @torch.no_grad()
    def initialize(self, x):
        # 用预训练编码器输出的聚类中心初始化，减少一开始没人使用的码字。
        centers = KMeans(len(self.vectors), n_init=1, random_state=42).fit(x.numpy())
        self.vectors.copy_(torch.tensor(centers.cluster_centers_))

    def forward(self, x):
        distance = torch.cdist(x, self.vectors)  # [B, 码本大小]
        code = distance.argmin(1)  # [B]
        nearest = self.vectors[code]  # [B, 16]
        # 第一项让码字靠近输入，第二项让编码器输出靠近选中的码字。
        code_loss = F.mse_loss(nearest, x.detach())
        commitment = F.mse_loss(x, nearest.detach())
        return nearest, code[:, None], code_loss + 0.25 * commitment  # [B, 16]，[B, 1]，标量


class VQVAE(nn.Module):
    def __init__(self, input_dim, quantizer):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 16))
        self.quantizer = quantizer
        self.decoder = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, input_dim))

    def forward(self, x):
        z = self.encoder(x)  # [B, 16]
        quantized, codes, penalty = self.quantizer(z)  # [B, 16]，[B, 层数]，标量
        # 直通估计。前向值为 quantized，反向对 z 的导数为 1。
        straight_through = z + (quantized - z).detach()  # [B, 16]
        return self.decoder(straight_through), codes, penalty  # [B, 特征数]，[B, 层数]，标量


def train_codec(vectors, quantizer):
    model = VQVAE(vectors.size(1), quantizer)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for epoch in range(30):
        if epoch == 5:
            quantizer.initialize(model.encoder(vectors).detach())
        for batch in vectors[torch.randperm(len(vectors))].split(256):
            if epoch < 5:  # 先只学压缩和解压
                reconstruction = model.decoder(model.encoder(batch))
                penalty = 0
            else:
                reconstruction, _, penalty = model(batch)
            loss = F.mse_loss(reconstruction, batch) + penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()
