"""小型 Transformer 编码电影历史，自回归预测下一部电影的四段语义 ID。"""

import torch
from torch import nn


class TIGER(nn.Module):
    def __init__(self, codes, length=8, dim=32):
        super().__init__()
        self.register_buffer("codes", codes)  # [电影数, 4]，最后一列解决碰撞
        self.levels = codes.size(1)
        self.vocab = int(codes.max()) + 1
        self.start = self.levels * self.vocab
        self.embed = nn.Embedding(self.start + 1, dim)
        self.position = nn.Embedding(length * self.levels + 1, dim)
        encoder = nn.TransformerEncoderLayer(dim, 4, 64, batch_first=True)
        decoder = nn.TransformerDecoderLayer(dim, 4, 64, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder, num_layers=1, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder, num_layers=1)
        self.output = nn.Linear(dim, self.vocab)

    def tokens(self, codes):
        # 不同码本的数字含义不同，给第 j 层加上 j * 词表大小。
        return codes + torch.arange(codes.size(-1)) * self.vocab

    def encode(self, history):
        items = self.codes[history.clamp(min=0)]  # [B, 历史长度, 4]
        ids = self.tokens(items).flatten(1)  # [B, 历史长度 × 4]
        pad = (history < 0).repeat_interleave(self.levels, dim=1)  # [B, 历史长度 × 4]
        # 起始符永远可见，空历史也能得到合法表示。
        ids = nn.functional.pad(ids, (1, 0), value=self.start)  # [B, 历史长度 × 4 + 1]
        pad = nn.functional.pad(pad, (1, 0), value=False)  # [B, 历史长度 × 4 + 1]
        x = self.embed(ids) + self.position(torch.arange(ids.size(1)))  # [B, 历史长度 × 4 + 1, D]
        return self.encoder(x, src_key_padding_mask=pad), pad

    def decode(self, memory, pad, prefix):
        ids = nn.functional.pad(self.tokens(prefix), (1, 0), value=self.start)  # [B, S]，S = 前缀长 + 1
        # 位置 j 只能读取已经生成的前 j 个码字。
        future = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).triu(1)  # [S, S]
        hidden = self.decoder(self.embed(ids), memory, tgt_mask=future, memory_key_padding_mask=pad)
        return self.output(hidden)  # [B, S, D] → [B, S, 词表大小]

    def forward(self, history, target):
        memory, pad = self.encode(history)
        # 教师强制。输入 [起始, a, b, c]，标签 [a, b, c, d]。
        return self.decode(memory, pad, self.codes[target, :-1])
