"""有本地数据时验证完整的切分边界。"""

import unittest

import pandas as pd
import torch

from stages.common import ROOT, seed_everything
from stages.common.data import MovieLens


@unittest.skipUnless((ROOT / "data/ml-1m/ratings.dat").exists(), "没有本地 MovieLens")
class MovieLensTests(unittest.TestCase):
    def test_temporal_history(self):
        seed_everything()
        data = MovieLens()
        self.assertEqual(len(data.train) + len(data.valid) + len(data.test), 1000209)
        for part in ["valid", "test"]:
            past = data.train if part == "valid" else pd.concat([data.train, data.valid])
            future = getattr(data, part)
            start = future.groupby("user").time.min()
            end = past.groupby("user").time.max()
            self.assertTrue((end.loc[start.index] < start).all())
            q = data.queries(part)
            self.assertFalse(q.seen[torch.arange(len(q.user)), q.target].any())
            self.assertEqual(q.user.unique().numel(), len(q.user))
            self.assertTrue((q.seen.gather(1, q.history.clamp(min=0)) | (q.history < 0)).all())
