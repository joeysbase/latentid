import unittest
import numpy as np
import torch
from movies import metrics, baskets, evaluate
from latentid import quantize, Generator
class MovieTests(unittest.TestCase):
    def test_tied_ratings_are_one_target(self):
        u, t, m, offset = baskets(
            np.array([[1, 4, 3], [1, 2, 3], [2, 1, 1], [1, 1, 4]])
        )
        self.assertEqual(t.tolist(), [3, 4, 1])
        self.assertEqual(offset.tolist(), [0, 2, 3, 4])
        self.assertEqual(m.tolist()[:2], [2, 4])

    def test_seen_removal(self):
        h = torch.ones((1, 6), dtype=torch.long)
        result = evaluate(
            (h, [np.array([1])], [np.array([0])], np.array([5])),
            lambda _: -torch.arange(60.0).view(1, -1),
        )
        self.assertEqual(result["NDCG@10"], 1.0)

    def test_equal_weight_per_user(self):
        ranking = np.tile(np.arange(50), (3, 1))
        res = metrics(ranking, [[1], [1], [51]], np.array([1, 1, 2]))
        self.assertEqual(res["Recall@50"], 0.5)
        self.assertAlmostEqual(res["NDCG@10"], 0.5 / np.log2(3))

class TokenTests(unittest.TestCase):
    def test_codebook(self):
        x = np.random.default_rng(4).normal(size=(88, 8))
        c, d = quantize(x)
        self.assertEqual(c.shape, (88, 3))
        self.assertTrue(np.all(np.diff(d) <= 0))
        self.assertTrue(np.array_equal(c, quantize(x)[0]))

    def test_collision_mass_and_path_score(self):
        codes = np.array([[1, 2, 3], [1, 2, 3], [0, 2, 4]])
        model = Generator(codes, np.array([3, 1, 2]))
        h = torch.tensor([[0, 1, 2, 3]])
        pred = model(h)[0]
        self.assertAlmostEqual((pred[0] - pred[1]).exp().item(), 3.0, places=4)
        self.assertAlmostEqual(
            model.loss(h, torch.tensor([2])).item(), -pred[2].item(), places=5
        )
        self.assertTrue(torch.isfinite(pred).all())


    def test_generator_filters_seen(self):
        from generate import generate

        model = Generator(np.tile([2, 2, 3], (20, 1)), np.arange(1, 21))
        self.assertEqual(generate(model, [19], 1), [(18, [2, 2, 3])])
