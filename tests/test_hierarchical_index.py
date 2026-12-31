import unittest

import numpy as np

from benchmarks.hierarchical_index import Hierarchy
from benchmarks.online_index import upper
from metrictm import matching_features, two_point_penalty


class HierarchicalIndexTest(unittest.TestCase):
    def test_balanced_splits_reference_decisions_and_permutation(self):
        rng = np.random.default_rng(591)
        length = 12
        matchings = np.stack([rng.permutation(length).reshape(-1, 2) for _ in range(3)])
        template = rng.normal(size=(length, 3))
        poses = np.stack([template * scale + rng.normal(scale=.03, size=template.shape)
                          for scale in np.linspace(1, 14, 129)])
        poses[1:17] = poses[0]
        features = np.stack([matching_features(p, matchings) for p in poses])
        for mode in ("box", "metric", "hybrid"):
            for order in (np.arange(len(poses)), rng.permutation(len(poses))):
                tree = Hierarchy(3, features, poses, .5, .8, mode)
                prior = []
                any_bulk = False
                for i in order:
                    cand, accept, reject, visits = tree.query(i)
                    self.assertEqual(bool(visits), bool(prior))
                    unseen = set(prior) - set(accept) - set(cand)
                    self.assertEqual(len(unseen), reject)
                    self.assertEqual(len(prior), len(accept) + len(cand) + reject)
                    if prior:
                        residual = (poses[prior] - poses[i]) / .5
                        score = (1 / (1 + (residual ** 2).sum(axis=2))).mean(axis=1)
                        high = upper(abs(features[prior] - features[i]), .5, length)
                        direct_accept = set(np.asarray(prior)[score >= .8])
                        direct_reject = set(np.asarray(prior)[high < .8])
                        self.assertTrue(set(accept) <= direct_accept)
                        self.assertTrue(unseen <= direct_reject)
                        any_bulk |= bool(reject or len(accept))
                    tree.insert(i)
                    prior.append(i)
                    if len(prior) in (3, 4, 45, len(poses)):
                        tree.check_invariants()
                self.assertTrue(any_bulk)
                self.assertFalse(tree.root.entries[0].leaf)

    def test_two_site_analytic_optimum_and_equality(self):
        lengths = np.array([0, 0, .1, .5, 1, 2, 4, 10, 15, 20, 20])
        poses = np.zeros((len(lengths), 2, 3))
        poses[:, 0, 0] = -lengths / 2
        poses[:, 1, 0] = lengths / 2
        features = lengths[:, None, None]
        for cutoff in (0., .5, .6, .8, 1.):
            for mode in ("box", "metric", "hybrid"):
                tree = Hierarchy(2, features, poses, 1., cutoff, mode)
                for i in range(len(poses)):
                    cand, accept, reject, _ = tree.query(i)
                    unseen = sorted(set(range(i)) - set(cand) - set(accept))
                    optimum = 1 - two_point_penalty(abs(lengths[:i] - lengths[i])) / 2
                    self.assertTrue(np.all(optimum[accept] >= cutoff))
                    self.assertTrue(np.all(optimum[unseen] < cutoff))
                    self.assertEqual(len(unseen), reject)
                    tree.insert(i)
                tree.check_invariants()

    def test_all_identical_does_not_break_ties_or_balance(self):
        features = np.zeros((181, 2, 2))
        poses = np.zeros((len(features), 4, 3))
        tree = Hierarchy(2, features, poses, 1, 1, "hybrid")
        for i in range(len(features)):
            cand, accept, reject, visits = tree.query(i)
            self.assertEqual(len(cand), 0)
            self.assertEqual(len(accept), i)
            self.assertEqual(visits, int(i > 0))
            self.assertEqual(reject, 0)
            tree.insert(i)
        tree.check_invariants()
        with self.assertRaises(ValueError):
            tree.insert(0)


if __name__ == "__main__":
    unittest.main()
