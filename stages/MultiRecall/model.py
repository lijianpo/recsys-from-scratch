"""比较协同过滤、双塔、相邻转移和热门四路候选。"""

import torch

from ItemCF.model import movie_similarity
from stages.NegativeSampling.model import build_model, tower_scores, train_tower
from stages.common.data import training_likes


def fit_channels(data):
    likes = training_likes(data)  # [用户数, 电影数]
    # 统计用户先后喜欢 A、B 的次数，得到有方向的转移表。
    events = data.train[data.train.rating >= 4]
    previous = events.groupby("user").movie.shift()
    valid = previous.notna()
    start = torch.tensor(previous[valid].to_numpy(), dtype=torch.long)  # [转移次数]
    end = torch.tensor(events.movie[valid].to_numpy())  # [转移次数]
    pair = start * data.n_movies + end  # [转移次数]，把 (A, B) 编成一个整数
    counts = torch.bincount(pair, minlength=data.n_movies**2)  # [电影数 × 电影数]
    return {
        "similarity": movie_similarity(likes),  # [电影数, 电影数]
        "popularity": likes.sum(0),  # [电影数]
        "transition": counts.reshape(data.n_movies, data.n_movies).float(),  # [电影数, 电影数]
        "tower": train_tower(data).state_dict(),
    }


class Channels:
    def __init__(self, data, state):
        self.data = data
        self.similarity = state["similarity"]
        self.popularity = state["popularity"]
        self.transition = state["transition"]
        self.tower = build_model(data)
        self.tower.load_state_dict(state["tower"])
        self.tower.eval()

    def retrieve(self, q, k):
        """每一路返回 [B, K] 个电影编号，过滤所有已评分影片。"""

        def top(scores):
            return scores.masked_fill(q.seen, -torch.inf).topk(k).indices

        # ItemCF 累加最近三部喜欢的电影的相似度。极小的热门分只用于打破平局。
        popular = self.popularity.expand_as(q.seen)  # [B, 电影数]
        tie_break = 1e-9 * popular
        cf = tie_break.clone()
        for movie in q.history[:, -3:].T:  # [B]
            cf += self.similarity[movie.clamp(min=0)] * (movie >= 0)[:, None]  # [B, 电影数]
        last = q.history[:, -1]  # [B]
        transition = self.transition[last.clamp(min=0)] * (last >= 0)[:, None]  # [B, 电影数]
        return {
            "ItemCF": top(cf),
            "YoutubeDNN": top(tower_scores(self.tower, self.data, q)),
            "Next": top(transition + tie_break),
            "Popular": top(popular),
        }


def interleave(first, second, k):
    """A1, B1, A2, B2... 只保留第一次出现的位置。"""
    pairs = torch.stack([first, second], dim=2).flatten(1)  # [B, 2K]
    return torch.tensor([list(dict.fromkeys(row))[:k] for row in pairs.tolist()])


def rrf(channels, weights, n_movies, k):
    """倒数排名融合。每一路的第 r 名贡献 weight / (60 + r)。"""
    first = next(iter(channels.values()))
    scores = torch.zeros(len(first), n_movies)  # [B, 电影数]
    for name, weight in weights.items():
        items = channels[name]  # [B, K]
        rank = torch.arange(1, items.size(1) + 1)  # [K]
        contribution = weight / (60 + rank)  # [K]
        scores.scatter_add_(1, items, contribution.expand_as(items))
    return scores.topk(k).indices  # [B, k]


def alternatives(channels, n_movies, k):
    cf, tower = channels["ItemCF"], channels["YoutubeDNN"]
    return {
        "交替": interleave(cf, tower, k),
        "双路": rrf(channels, {"ItemCF": 1, "YoutubeDNN": 1}, n_movies, k),
        "四路": rrf(
            channels, {"ItemCF": 1, "YoutubeDNN": 1, "Next": 0.5, "Popular": 0.2}, n_movies, k
        ),
    }
