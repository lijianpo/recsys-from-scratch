"""在服务边界转换 MovieLens 原始 ID，模型内部始终使用行号。"""

import torch

from stages.Metrics.model import diversity
from stages.common import load, seed_everything
from stages.common.data import MovieLens, Queries
from stages.RecSysPipeline.model import Pipeline


class Recommender:
    def __init__(self):
        seed_everything()
        data = MovieLens()
        self.pipeline = Pipeline(data, load("RecSysPipeline"))
        self.user_index = {int(uid): i for i, uid in enumerate(data.users.id)}
        self.movie_index = {int(mid): i for i, mid in enumerate(data.movies.id)}
        self.catalog = data.movies.to_dict("records")
        self.history = data.train.groupby("user")
        self.genres = data.genres

    def make_query(self, user_id, favorites):
        if user_id not in self.user_index:
            raise ValueError("找不到该用户")
        user = self.user_index[user_id]
        if favorites is None:
            # 省略 favorites 时，回放该用户训练段末尾的状态。
            past = self.history.get_group(user)
            liked = past.movie[past.rating >= 4].tolist()[-20:]
            exclude = past.movie.tolist()
        else:
            if len(set(favorites)) != len(favorites):
                raise ValueError("电影不能重复")
            if any(mid not in self.movie_index for mid in favorites):
                raise ValueError("找不到该电影")
            # 手选历史只替换近期兴趣。用户画像和长期 ID 仍来自指定用户。
            liked = [self.movie_index[mid] for mid in favorites]
            exclude = liked
        history = torch.tensor([[-1] * (20 - len(liked)) + liked])  # [1, 20]，左侧补 -1
        seen = torch.zeros(1, len(self.catalog), dtype=torch.bool)  # [1, 电影数]
        seen[0, exclude] = True
        return Queries(torch.tensor([user]), history, seen, torch.tensor([-1]))

    def recommend(self, user_id, favorites, relevance, mode):
        q = self.make_query(user_id, favorites)
        result = self.pipeline.recommend(q, relevance, mode)
        history = q.history[0].tolist()
        favorites = [self.catalog[m] for m in history if m >= 0]
        final_rank = {item: i + 1 for i, item in enumerate(result["final"][0].tolist())}
        sources = {}
        for channel, ids in result["channels"].items():
            if mode in ("fusion", channel):
                for i, item in enumerate(ids[0].tolist()):
                    sources.setdefault(item, {})[channel] = i + 1

        rows = []
        for i, item in enumerate(result["rank"][0].tolist()):
            weights = result["attention"][0, i][q.history[0] >= 0]
            rows.append(
                {
                    **self.catalog[item],
                    "rank": i + 1,
                    "final_rank": final_rank.get(item),
                    "score": result["score"][0, i].item(),
                    "sources": sources[item],
                    "like": result["like"][0, i].item(),
                    "love": result["love"][0, i].item(),
                    "attention": weights.tolist(),
                }
            )
        return {
            "movies": rows,
            "history": favorites,
            "counts": [result[key].size(1) for key in ["recall", "coarse", "rank", "final"]],
            "before": diversity(self.genres[result["rank"][:, :20]]),
            "after": diversity(self.genres[result["final"]]),
            "milliseconds": [round(t * 1000, 2) for t in result["seconds"]],
        }
