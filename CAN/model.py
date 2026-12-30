"""第 2 步:定义 CAN(Co-Action Network,共同作用网络)模型。

    候选电影 -> 一长串参数 -> 拆成一个小网络的权重 --+
                                                      +--> 每部历史电影通过这个小网络 -> 求和 --+
    历史电影 -> 向量 ---------------------------------+                                          +--> MLP -> 分数
    DIN 的部分(用户特征、候选电影、注意力兴趣)------------------------------------------------+

核心思想:"看过 A,候选是 B" 这种组合很有用,但给每一对组合都存一个向量,参数太多。
如果只用两个向量相乘来表示,又太简单。
CAN 的办法:每部候选电影拥有自己的小网络,让历史电影通过这个网络。
参数量和电影数成正比,而不是和 "电影数 x 电影数" 成正比。
"""
import torch
import torch.nn as nn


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


class CoAction(nn.Module):
    """共同作用单元:用候选电影的参数组成一个两层小网络(8 -> 8 -> 4)。"""

    def __init__(self, num_movies, in_dim=8, out_dim=4):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.size1 = in_dim * in_dim    # 第一层的权重个数:64
        self.size2 = in_dim * out_dim   # 第二层的权重个数:32
        self.weight_table = nn.Embedding(num_movies, self.size1 + self.size2)  # 作为网络参数
        self.input_table = nn.Embedding(num_movies, in_dim, padding_idx=0)     # 作为网络输入
        nn.init.normal_(self.weight_table.weight, std=0.1)

    def forward(self, movie, history, mask):
        params = self.weight_table(movie)                                          # [B, 96]
        w1 = params[:, :self.size1].view(-1, self.in_dim, self.in_dim)             # [B, 8, 8]
        w2 = params[:, self.size1:].view(-1, self.in_dim, self.out_dim)            # [B, 8, 4]
        h = self.input_table(history)                                              # [B, 20, 8]
        h = torch.tanh(torch.bmm(h, w1))                                           # [B, 20, 8]
        h = torch.tanh(torch.bmm(h, w2))                                           # [B, 20, 4]
        return (h * mask.unsqueeze(2)).sum(dim=1)                                  # 求和:[B, 4]


class CAN(nn.Module):
    def __init__(self, user_sizes, movie_genre, embed_dim=16):
        super().__init__()
        self.embedding = FeatureEmbedding(user_sizes, movie_genre, embed_dim)
        dim = self.embedding.movie_dim
        self.attention = Attention(dim)
        self.co_action = CoAction(len(movie_genre))
        self.mlp = make_mlp(self.embedding.user_dim + dim * 2 + self.co_action.out_dim)

    def forward(self, user_x, movie, history):
        mask = history > 0                          # True 表示真实的电影
        user = self.embedding.user(user_x)
        target = self.embedding.movie(movie)        # [B, D]
        vec = self.embedding.movie(history)         # [B, 20, D]

        # 和 DIN 相同的部分
        weight = self.attention(target, vec, mask)  # [B, 20]
        interest = (weight.unsqueeze(2) * vec).sum(dim=1)  # [B, D]

        # CAN 新增的部分
        co_action = self.co_action(movie, history, mask)   # [B, 4]

        # 注意这里还没有做 sigmoid,值不是概率
        return self.mlp(torch.cat([user, target, interest, co_action], dim=1)).squeeze(1)  # [B]
