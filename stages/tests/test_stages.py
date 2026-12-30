"""小样本单元测试。无需下载数据或读取模型权重。"""

import unittest
from types import SimpleNamespace

import pandas as pd
import torch

from stages.ABTest.model import compare
from stages.FeatureEngineering.model import past_stats
from stages.HSTU.model import HSTUBlock
from stages.Metrics.model import diversity, gauc, topk_metrics
from stages.MultiObjective.model import combine, ndcg
from stages.MultiRecall.model import interleave, rrf
from stages.common import seed_everything
from stages.common.data import split_ratings
from stages.common.sequences import training_windows
from stages.RecSysPipeline.model import history_attention
from stages.RQVAE.model import unique_ids
from stages.SampleBias.model import estimate
from stages.TIGER.model import TIGER
from stages.TIGER.search import build_trie, generate
from stages.VQVAE.model import VQVAE, Codebook


class DataTests(unittest.TestCase):
    def test_split_keeps_ties(self):
        rows = pd.DataFrame({"user": [0] * 10, "time": [1, 2, 3, 4, 5, 6, 7, 8, 8, 9]})
        train, valid, test = split_ratings(rows)
        self.assertEqual(train.time.tolist()[-2:], [8, 8])
        self.assertTrue(valid.empty)
        self.assertEqual(test.time.tolist(), [9])

    def test_statistics_exclude_current_second(self):
        rows = pd.DataFrame({"user": [1, 1, 1, 1], "time": [1, 2, 2, 3], "rating": [5, 1, 5, 1]})
        stats = past_stats(rows, rows, "user")
        self.assertEqual(stats[0].tolist(), [0, 0.5, 0])
        torch.testing.assert_close(stats[1], stats[2])
        self.assertAlmostEqual(stats[1, 1].item(), 6 / 11)
        self.assertAlmostEqual(stats[3, 1].item(), 7 / 13)

    def test_training_windows(self):
        rows = pd.DataFrame(
            {"user": [0, 0, 0, 1, 1], "movie": [0, 1, 2, 2, 1], "rating": [5, 2, 4, 4, 5]}
        )
        users, history, targets = training_windows(SimpleNamespace(train=rows), length=2)
        self.assertEqual(history.tolist(), [[-1, 0], [-1, 2]])
        self.assertEqual(users.tolist(), [0, 1])
        self.assertEqual(targets.tolist(), [2, 1])


class RankingTests(unittest.TestCase):
    def test_gauc_ties_and_single_class(self):
        # 用户 0 的 AUC 是 1/2，用户 1 是 1，用户 2 只有正样本。
        value = gauc([0, 0, 1, 1, 1, 2], [1, 0, 1, 0, 0, 1], [1, 1, 3, 2, 1, 0])
        self.assertAlmostEqual(value, 0.8)

    def test_one_target_and_padding(self):
        metrics = topk_metrics(torch.tensor([[0, 1], [1, -1]]), torch.tensor([1, 2]), 4)
        self.assertEqual(metrics["覆盖率"], 0.5)
        self.assertEqual(metrics["Recall@2"], 0.5)
        self.assertAlmostEqual(metrics["NDCG@2"], 0.3154649, places=6)

    def test_diversity(self):
        genres = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
        self.assertAlmostEqual(diversity(genres), 2 / 3)

    def test_recall_fusion(self):
        first, second = torch.tensor([[0, 1, 2]]), torch.tensor([[1, 3, 4]])
        self.assertEqual(interleave(first, second, 3).tolist(), [[0, 1, 3]])
        top = rrf({"a": first, "b": second}, {"a": 1, "b": 1}, 5, 3)
        self.assertEqual(top[0, 0].item(), 1)
        self.assertEqual(len(top.unique()), 3)

    def test_multiobjective(self):
        self.assertAlmostEqual(combine(0.8, 0.4, 0.25), 0.7)
        self.assertEqual(ndcg([0, 0, 1], [1, 2, 0], [0.3, 0.9, 0.1]), 1)

    def test_attention_empty_and_masked(self):
        _, weights = history_attention(
            torch.eye(2), torch.tensor([[-1, -1], [-1, 0]]), torch.tensor([[0], [1]])
        )
        self.assertEqual(weights.tolist(), [[[0, 0]], [[0, 1]]])


class SimulationTests(unittest.TestCase):
    def test_ab_identical(self):
        a = torch.tensor([0, 1, 1, 0])
        diff, low, high, p = compare(a, a)
        self.assertEqual((diff, p), (0, 1))
        self.assertAlmostEqual(low, -high)

    def test_ips(self):
        arm = torch.tensor([0, 0, 0, 1])
        logging = torch.tensor([0.75, 0.25])
        target = torch.tensor([0.5, 0.5])
        self.assertAlmostEqual(estimate(arm, arm.float(), logging, target)["IPS"].item(), 0.5)
        with self.assertRaises(ValueError):
            estimate(arm, arm.float(), torch.tensor([1.0, 0.0]), target)


class SequenceTests(unittest.TestCase):
    def setUp(self):
        seed_everything()

    def test_codebook_gradients(self):
        model = VQVAE(6, Codebook())
        reconstruction, codes, penalty = model(torch.randn(8, 6))
        (reconstruction.square().mean() + penalty).backward()
        self.assertEqual(codes.shape, (8, 1))
        self.assertGreater(model.encoder[0].weight.grad.abs().sum(), 0)
        self.assertGreater(model.quantizer.vectors.grad.abs().sum(), 0)

    def test_prefix_search(self):
        codes = unique_ids(torch.tensor([[0, 1], [0, 1], [1, 0], [1, 1]]))
        self.assertEqual(codes.unique(dim=0).size(0), 4)
        model = TIGER(codes, length=2).eval()
        history = torch.tensor([[0, 1], [-1, -1]])
        seen = torch.tensor([[True, True, False, False], [False, False, True, True]])
        top = generate(model, build_trie(codes), history, seen, k=2, width=4)
        self.assertEqual(top.sort(1).values.tolist(), [[2, 3], [0, 1]])

    def test_hstu_causality(self):
        block = HSTUBlock(8, 4).eval()
        valid = torch.tensor([[False, True, True, True]])
        x = torch.randn(1, 4, 8)
        before = block(x, valid)
        x[:, 0] += 100
        x[:, -1] = torch.randn(8)
        torch.testing.assert_close(before[:, :3], block(x, valid)[:, :3])
