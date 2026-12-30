"""第 2 步:定义 MIND(Multi-Interest Network with Dynamic routing)多兴趣召回模型。

    历史 50 部 -> 动态路由(把历史自动分成几组)-> 4 个兴趣胶囊 --+
                                                                 +--> 全连接 -> 4 个用户向量
    用户画像 ----------------------------------------------------+

    训练:根据目标电影,对 4 个用户向量加权求和(标签感知注意力)
    召回:4 个用户向量各自去找相似的电影,每部电影取最高分

核心思想:一个人可能同时喜欢动画片和战争片。只用一个向量,就只能取 "中间值",
两边都不像。MIND 给每个用户生成多个向量,一个向量代表一种兴趣。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UserProfile(nn.Module):
    """用户画像(性别、年龄、职业):每个特征查一张 Embedding 表,然后拼接。"""

    def __init__(self, user_sizes, embed_dim=16):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(size, embed_dim) for size in user_sizes])
        self.output_dim = len(user_sizes) * embed_dim

    def forward(self, user_x):
        return torch.cat([t(user_x[:, i]) for i, t in enumerate(self.tables)], dim=1)  # [B, 48]


def squash(x):
    """胶囊网络的激活函数:方向不变,把向量的长度压缩到 0~1 之间。"""
    length2 = (x ** 2).sum(dim=-1, keepdim=True)
    return length2 / (1 + length2) * x / torch.sqrt(length2 + 1e-9)


class DynamicRouting(nn.Module):
    """动态路由:类似聚类,把相似的历史电影分到同一个兴趣中。"""

    def __init__(self, dim, num_interests, history_len, num_iterations=3):
        super().__init__()
        self.num_iterations = num_iterations
        self.transform = nn.Linear(dim, dim, bias=False)
        # 初始的分配分数。必须是随机数:如果都相同,所有兴趣会永远一模一样。固定不变,不参与训练
        self.register_buffer("initial_score", torch.randn(num_interests, history_len))

    def forward(self, x, mask):
        # x:历史电影 [B, 50, D];mask:[B, 50],True 表示真实的电影
        x = self.transform(x)
        score = self.initial_score.expand(len(x), -1, -1)          # [B, 4, 50]
        for i in range(self.num_iterations):
            # 1. 每部电影在 4 个兴趣之间分配,权重的和为 1;填充的权重为 0
            weight = torch.softmax(score, dim=1) * mask.unsqueeze(1)  # [B, 4, 50]
            # 2. 每个兴趣 = 分配给它的电影加权求和
            interest = squash(torch.bmm(weight, x))                   # [B, 4, D]
            # 3. 电影和哪个兴趣越像,下一次就越多地分配给它。这一步只是调整分配,不需要梯度
            if i < self.num_iterations - 1:
                score = score + torch.bmm(interest, x.transpose(1, 2)).detach()
        return interest


class MIND(nn.Module):
    def __init__(self, user_sizes, num_movies, history_len, dim=64, num_interests=4):
        super().__init__()
        self.num_interests = num_interests
        # 电影向量表。历史中的电影和候选电影共用。编号 0 是填充,向量固定为全 0
        self.movie_table = nn.Embedding(num_movies + 1, dim, padding_idx=0)
        nn.init.normal_(self.movie_table.weight, std=0.02)
        self.movie_table.weight.data[0] = 0
        self.profile = UserProfile(user_sizes)
        self.routing = DynamicRouting(dim, num_interests, history_len)
        self.mlp = nn.Sequential(nn.Linear(dim + self.profile.output_dim, 128), nn.ReLU(),
                                 nn.Linear(128, dim))

    def user_vector(self, user_x, history):
        """返回多个用户向量 [B, 4, D],B 是 batch 大小。"""
        mask = history > 0
        interest = self.routing(self.movie_table(history), mask)               # [B, 4, D]
        profile = self.profile(user_x).unsqueeze(1).expand(-1, self.num_interests, -1)
        x = F.normalize(self.mlp(torch.cat([interest, profile], dim=2)), dim=2)  # [B, 4, D]

        # 历史短的用户兴趣也少:兴趣个数 = log2(历史长度),最少 1 个,最多 4 个。多余的清零
        length = mask.sum(dim=1).clamp(min=1).float()
        number = torch.log2(length).floor().clamp(min=1, max=self.num_interests)  # [B]
        keep = torch.arange(self.num_interests) < number.unsqueeze(1)             # [B, 4]
        return x * keep.unsqueeze(2)

    def movie_vector(self, movie):
        """候选电影的向量,长度为 1,这样点积就是余弦相似度。线上可以提前算好存起来。"""
        return F.normalize(self.movie_table(movie), dim=-1)
