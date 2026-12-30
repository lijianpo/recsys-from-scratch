"""第 2 步:定义 ClickPrompt 模型。

    ID 特征 -> CTR 模型(DCN-V2)-> 表示 q -> 提示生成网络 -> 每层 2 个软提示 ---+
                                                                              |
    文字 "user id is 12. ... movie title is ..." -> BERT(每一层的前面插入软提示)<-+

核心思想:把 CTR 模型当作语言模型的 "软提示" 生成器。
    预训练:遮住部分文字,让 BERT 借助软提示猜出来。例如要猜出 "user id is [MASK]",
           BERT 只能从软提示中找答案,于是 CTR 模型必须把 ID 信息编码进软提示;
           同时 BERT 的语义知识(如 "animation" 和 "children's" 相近)也通过梯度传回 CTR 模型
    微调:只微调 CTR 模型,线上不需要 BERT,速度和普通 CTR 模型一样
"""
import torch
import torch.nn as nn
from transformers import BertForMaskedLM


class FeatureEmbedding(nn.Module):
    """每个特征一张 Embedding 表,把编号变成向量。"""

    def __init__(self, feature_sizes, embed_dim):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(size, embed_dim) for size in feature_sizes])
        for table in self.tables:
            nn.init.normal_(table.weight, std=0.01)  # 从很小的随机数开始,训练更稳定

    def forward(self, x):
        # [B, 特征数] -> [B, 特征数, embed_dim],B 是 batch 大小
        return torch.stack([table(x[:, i]) for i, table in enumerate(self.tables)], dim=1)


class CrossLayer(nn.Module):
    """交叉层:新的 x = x0 * (W x + b) + x

    x0 是最初的输入。每一层都让当前的 x 再和 x0 交叉一次。
    """

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)  # 权重 W 是一个矩阵(DCN 中是一个向量)

    def forward(self, x0, x):
        return x0 * self.linear(x) + x  # 对应位置相乘:[B, dim]


def make_mlp(input_dim):
    """Deep 部分:多层全连接网络。"""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU())


class CTRModel(nn.Module):
    """CTR 模型:结构和 DCNV2 目录中的 DCN-V2 相同,只是把 "得到表示 q" 和 "打分" 拆成两步。"""

    def __init__(self, feature_sizes, embed_dim=16, num_cross_layers=3):
        super().__init__()
        self.embedding = FeatureEmbedding(feature_sizes, embed_dim)
        input_dim = len(feature_sizes) * embed_dim
        self.cross_layers = nn.ModuleList(
            [CrossLayer(input_dim) for _ in range(num_cross_layers)])
        self.mlp = make_mlp(input_dim)
        self.output_dim = input_dim + 64
        self.output = nn.Linear(self.output_dim, 1)

    def represent(self, x):
        """得到样本的表示 q:[B, output_dim],B 是 batch 大小。"""
        x0 = self.embedding(x).flatten(start_dim=1)
        cross = x0
        for layer in self.cross_layers:
            cross = layer(x0, cross)
        return torch.cat([cross, self.mlp(x0)], dim=1)

    def forward(self, x):
        # 注意这里还没有做 sigmoid,值不是概率
        return self.output(self.represent(x)).squeeze(1)  # [B]


class ClickPrompt(nn.Module):
    def __init__(self, feature_sizes, bert_dir, num_prompts=2):
        super().__init__()
        self.ctr = CTRModel(feature_sizes)
        bert = BertForMaskedLM.from_pretrained(bert_dir, attn_implementation="eager")
        self.bert = bert.bert      # BERT 主体
        self.mlm_head = bert.cls   # 根据 BERT 的输出猜被遮住的词
        self.num_layers = self.bert.config.num_hidden_layers  # 2
        self.hidden_dim = self.bert.config.hidden_size        # 128
        self.num_prompts = num_prompts
        # 提示生成网络:每层的每个软提示各一个,都是 tanh 激活的两层网络(和论文相同)
        self.prompt_generators = nn.ModuleList([
            nn.Sequential(nn.Linear(self.ctr.output_dim, self.hidden_dim), nn.Tanh(),
                          nn.Linear(self.hidden_dim, self.hidden_dim))
            for _ in range(self.num_layers * num_prompts)])

    def make_prompts(self, x):
        """CTR 模型的表示 q -> 软提示:[B, 层数, 每层提示数, hidden_dim]。"""
        q = self.ctr.represent(x)
        prompts = torch.stack([generate(q) for generate in self.prompt_generators], dim=1)
        return prompts.view(len(x), self.num_layers, self.num_prompts, self.hidden_dim)

    def forward(self, x, tokens):
        """BERT 逐层计算,每一层都在文字前面插入这一层的软提示。返回文字位置的输出 [B, 文字长度, hidden_dim]。"""
        prompts = self.make_prompts(x)
        h = self.bert.embeddings(input_ids=tokens)  # [B, 文字长度, hidden_dim]

        # 注意力遮挡:软提示和文字都能看,填充位置不看。0 表示能看,-10000 表示不看
        can_see = torch.cat([torch.ones(len(x), self.num_prompts, dtype=torch.bool), tokens > 0], dim=1)
        attention_mask = (~can_see)[:, None, None, :] * -1e4

        for i, layer in enumerate(self.bert.encoder.layer):
            out = layer(torch.cat([prompts[:, i], h], dim=1), attention_mask=attention_mask)
            h = out[:, self.num_prompts:]  # 只保留文字位置;下一层会放入新的软提示
        return h
