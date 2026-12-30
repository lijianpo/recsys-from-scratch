"""第 2 步:定义 MIMN(Multi-channel user Interest Memory Network,多通道兴趣记忆网络)模型。

    历史 1 -> 历史 2 -> ... -> 历史 20    按时间顺序,一部一部地读
       |         |                |
       v         v                v
    [ 记忆:固定 4 个格子,每读一部电影就更新一次 ]  -> 每个格子代表一种兴趣
                                       |
    候选电影 ------- 注意力 -----------+--> 兴趣向量 --+
    用户特征、候选电影、控制器状态 --------------------+--> MLP -> 分数

核心思想:DIN 线上打分时要读用户的整个历史,历史越长越慢。
MIMN 把历史压缩进固定大小的 "记忆"。用户每看一部电影就更新一次记忆,
打分时只读记忆,速度和历史长度无关。论文把更新记忆的服务叫做 UIC(用户兴趣中心)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEmbedding(nn.Module):
    """把用户特征和电影编号变成向量。"""

    def __init__(self, user_sizes, movie_genre, embed_dim):
        super().__init__()
        # movie_genre[i] 是第 i 部电影的类型。它不需要训练,所以用 buffer 保存
        self.register_buffer("movie_genre", movie_genre)
        self.user_tables = nn.ModuleList([nn.Embedding(size, embed_dim) for size in user_sizes])
        # padding_idx=0:编号 0 是填充,它的向量固定为全 0
        self.movie_table = nn.Embedding(len(movie_genre), embed_dim, padding_idx=0)
        self.genre_table = nn.Embedding(int(movie_genre.max()) + 1, embed_dim, padding_idx=0)
        self.user_dim = len(user_sizes) * embed_dim
        self.movie_dim = embed_dim * 2  # 电影向量 = 电影 id 向量 + 类型向量(拼接)

    def user(self, user_x):
        return torch.cat([t(user_x[:, i]) for i, t in enumerate(self.user_tables)], dim=1)  # [B, user_dim]

    def movie(self, movie):
        """候选电影和历史电影共用同一套 Embedding。"""
        genre = self.movie_genre[movie]
        return torch.cat([self.movie_table(movie), self.genre_table(genre)], dim=-1)  # [..., D]


class Attention(nn.Module):
    """计算每部历史电影的权重:和候选电影越相关,权重越大。"""

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim * 4, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, target, history, mask):
        # target:候选电影 [B, D];history:历史电影 [B, 20, D];B 是 batch 大小,D 是向量维度
        # mask:[B, 20],True 表示真实的电影,False 表示填充
        target = target.unsqueeze(1).expand_as(history)  # 复制 20 份:[B, 20, D]

        # 把两部电影的向量,以及它们的差、乘积拼在一起,交给小网络判断相关程度
        x = torch.cat([history, target, history - target, history * target], dim=2)
        score = self.mlp(x).squeeze(2)  # [B, 20]

        # 填充位置设成很小的数,softmax 之后权重就接近 0
        score = score.masked_fill(~mask, -1e9)
        return torch.softmax(score, dim=1)  # [B, 20],每行的和为 1


def make_mlp(input_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU(),
                         nn.Linear(64, 1))


class InterestMemory(nn.Module):
    """记忆网络(来自神经图灵机 NTM)+ 兴趣归纳单元(MIU)。"""

    def __init__(self, dim, num_slots=4):
        super().__init__()
        self.initial_memory = nn.Parameter(torch.randn(num_slots, dim) * 0.1)  # 记忆的初始内容
        self.controller = nn.GRUCell(dim * 2, dim)       # 控制器:决定怎么读、怎么写
        self.read_key = nn.Linear(dim, dim)              # 想读什么内容
        self.write_key = nn.Linear(dim, dim)             # 想写到哪里
        self.erase = nn.Linear(dim, dim)                 # 擦掉多少旧内容
        self.add = nn.Linear(dim, dim)                   # 写入什么新内容
        self.induction = nn.GRUCell(dim * 2, dim)        # 兴趣归纳:记录每种兴趣的变化过程

    @staticmethod
    def address(key, memory):
        """寻址:key 和哪个格子的内容越像,权重越大。返回 [B, 4],和为 1。"""
        return torch.softmax(5 * F.cosine_similarity(key.unsqueeze(1), memory, dim=2), dim=1)

    def forward(self, history, mask):
        # history:[B, 20, D];mask:[B, 20],True 表示真实的电影
        B, length, D = history.shape
        memory = self.initial_memory.expand(B, -1, -1)   # 记忆:[B, 4, D]
        interest = torch.zeros_like(memory)              # 每种兴趣的状态:[B, 4, D]
        state = read = history.new_zeros(B, D)
        num_slots = memory.shape[1]

        for t in range(length):
            movie = history[:, t]                                              # [B, D]
            new_state = self.controller(torch.cat([movie, read], dim=1), state)

            # 1. 读:从相关的格子里取出内容
            read_weight = self.address(self.read_key(new_state), memory)       # [B, 4]
            new_read = (read_weight.unsqueeze(2) * memory).sum(dim=1)          # [B, D]

            # 2. 写:先擦掉一部分旧内容,再加入新内容
            w = self.address(self.write_key(new_state), memory).unsqueeze(2)   # [B, 4, 1]
            erase = torch.sigmoid(self.erase(new_state)).unsqueeze(1)          # [B, 1, D]
            add = torch.tanh(self.add(new_state)).unsqueeze(1)                 # [B, 1, D]
            new_memory = memory * (1 - w * erase) + w * add                    # [B, 4, D]

            # 3. 兴趣归纳:电影和哪个格子相关,就更新哪种兴趣
            movies = (read_weight.unsqueeze(2) * movie.unsqueeze(1))           # [B, 4, D]
            gru_input = torch.cat([new_memory, movies], dim=2).view(-1, D * 2)
            new_interest = self.induction(gru_input, interest.reshape(-1, D)).view(B, num_slots, D)

            # 4. 如果这一步是填充,就什么都不更新
            real = mask[:, t].unsqueeze(1)                                     # [B, 1]
            state = torch.where(real, new_state, state)
            read = torch.where(real, new_read, read)
            memory = torch.where(real.unsqueeze(2), new_memory, memory)
            interest = torch.where(real.unsqueeze(2), new_interest, interest)
        return interest, state


class MIMN(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16):
        super().__init__()
        self.embedding = FeatureEmbedding(user_sizes, movie_genre, embed_dim)
        dim = self.embedding.movie_dim
        self.memory = InterestMemory(dim)
        self.attention = Attention(dim)
        self.mlp = make_mlp(self.embedding.user_dim + dim * 3)

    def forward(self, user_x, movie, history):
        user = self.embedding.user(user_x)
        target = self.embedding.movie(movie)       # [B, D]

        # 1. 把历史读进记忆。这一步和候选电影无关,线上可以提前算好
        slots, state = self.memory(self.embedding.movie(history), history > 0)  # [B, 4, D], [B, D]

        # 2. 候选电影只和 4 种兴趣做注意力,不用再看整个历史
        mask = torch.ones(slots.shape[:2], dtype=torch.bool)
        weight = self.attention(target, slots, mask)             # [B, 4]
        interest = (weight.unsqueeze(2) * slots).sum(dim=1)      # [B, D]

        # 注意这里还没有做 sigmoid,值不是概率
        return self.mlp(torch.cat([user, target, interest, state], dim=1)).squeeze(1)  # [B]
