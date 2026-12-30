"""一张候选表如何从 500 部电影变成 20 部。所有阶段使用同一套电影行号。"""

from time import perf_counter

import torch
from torch.nn import functional as F

from MMR.model import mmr
from stages.CoarseRanking.model import SmallMLP, keep_top, score_candidates
from stages.MultiObjective.model import Rankers, combine
from stages.MultiRecall.model import Channels, rrf

WEIGHTS = {"ItemCF": 1, "YoutubeDNN": 1, "Next": 0.5, "Popular": 0.2}


def history_attention(genres, history, candidates):
    """候选关注哪些历史电影？用类型余弦相似度做无参数的点积注意力。"""
    items = F.normalize(genres[candidates], dim=-1)  # [B, 候选数, 类型数]
    past = F.normalize(genres[history.clamp(min=0)], dim=-1)  # [B, 历史长度, 类型数]
    similarity = items @ past.transpose(1, 2)  # [B, 候选数, 历史长度]
    valid = history[:, None, :] >= 0  # [B, 1, 历史长度]
    logits = (similarity / 0.25).masked_fill(~valid, -1e9)
    attention = logits.softmax(-1) * valid  # [B, 候选数, 历史长度]，无历史时全为 0
    return (attention * similarity).sum(-1), attention  # [B, 候选数]，[B, 候选数, 历史长度]


class Pipeline:
    def __init__(self, data, state):
        self.data = data
        self.channels = Channels(data, state["recall"])
        self.coarse = SmallMLP(data.sizes)
        self.coarse.load_state_dict(state["coarse"])
        self.rankers = Rankers(data.sizes, state["rankers"])
        self.weight = state["weight"]

    @torch.inference_mode()
    def recommend(self, q, relevance=0.92, mode="fusion"):
        start = perf_counter()
        # 1. 四路各取 500 部，按名次融合。也可以选择只看某一路。
        channels = self.channels.retrieve(q, 500)
        if mode == "fusion":
            candidates = rrf(channels, WEIGHTS, self.data.n_movies, 500)  # [B, 500]
        else:
            candidates = channels[mode]  # [B, 500]
        recalled = perf_counter()

        # 2. 小网络给 500 部打分。召回排序代表近期兴趣，保留一部分贡献。
        score = score_candidates(self.coarse, self.data, q.user, candidates)  # [B, 500]
        prior = 1 / (1 + torch.arange(500) / 50)  # [500]
        shortlist = keep_top(candidates, 0.3 * score + 0.7 * prior, 100)  # [B, 100]
        filtered = perf_counter()

        # 3. 对 100 部分别估计喜欢、非常喜欢的概率，结合最近兴趣选出 50 部。
        users = q.user[:, None].expand_as(shortlist)  # [B, 100]
        x = self.data.features(users.flatten(), shortlist.flatten())  # [B × 100, 6]
        like, love = self.rankers.probabilities(x)  # [B × 100]，[B × 100]
        preference = combine(like, love, self.weight).reshape_as(shortlist)  # [B, 100]
        interest, attention = history_attention(self.data.genres, q.history, shortlist)
        prior = 1 / (1 + torch.arange(100) / 20)  # [100]
        score = 0.45 * preference + 0.15 * interest + 0.4 * prior  # [B, 100]
        values, order = score.topk(50)  # [B, 50]，[B, 50]
        ranked = shortlist.gather(1, order)  # [B, 50]
        sorted_at = perf_counter()

        # 4. MMR 依次选出 20 部，避免类型过度重复。
        genre = F.normalize(self.data.genres[ranked], dim=-1)  # [B, 50, 类型数]
        positions = mmr(values, genre, k=20, lam=relevance)  # [B, 20]
        final = ranked.gather(1, positions)  # [B, 20]
        end = perf_counter()
        return {
            "recall": candidates,
            "coarse": shortlist,
            "rank": ranked,
            "final": final,
            "channels": channels,
            "score": values,
            "positions": positions,
            "attention": attention.gather(1, order[:, :, None].expand(-1, -1, q.history.size(1))),
            "like": like.reshape_as(shortlist).gather(1, order),
            "love": love.reshape_as(shortlist).gather(1, order),
            "seconds": [
                recalled - start,
                filtered - recalled,
                sorted_at - filtered,
                end - sorted_at,
            ],
        }
