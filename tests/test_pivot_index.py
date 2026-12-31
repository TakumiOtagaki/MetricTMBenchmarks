import unittest
import numpy as np

from benchmarks.pivot_index import PivotBlocks, pivot_diagnostics, replay
from benchmarks.online_index import upper
from metrictm import matching_features


class PivotIndexTest(unittest.TestCase):
    def test_causal_insertion_split_and_pivot_exclusion(self):
        rng = np.random.default_rng(2101)
        length = 10
        scales = np.array([1, 100, 20, 9] + list(rng.integers(1, 60, size=77)))
        # The first four span deliberately different segment lengths.
        coords = rng.normal(size=(length, 3)) * scales[:, None, None]
        edges = np.stack([rng.permutation(length).reshape(-1, 2) for _ in range(8)])
        values = np.stack([matching_features(x, edges) for x in coords])
        for tau in (.8, .95, 1):
            active = np.full_like(values, np.nan)
            trees = [PivotBlocks(active, length, 1., tau, capacity=3, pivots=4, mode=m)
                     for m in ("box", "pivot", "both")]
            for i in range(len(coords)):
                active[i] = values[i]
                direct = set(np.flatnonzero(upper(abs(values[:i]-values[i]), 1., length) >= tau))
                candidates = []
                for tree in trees:
                    ids, rejected = tree.query(i)
                    candidates.append(set(ids))
                    self.assertEqual(len(ids)+rejected, i)
                    self.assertTrue(direct <= set(ids))
                    if tree.use_pivot and i >= 4:
                        self.assertTrue(np.isfinite(tree.pdist[i]).all())
                    tree.insert(i)
                    if i >= 3:
                        for group, members in enumerate(tree.members):
                            if tree.use_pivot:
                                stored = tree.pdist[members]
                                np.testing.assert_array_equal(stored.min(axis=0), tree.pmin[group])
                                np.testing.assert_array_equal(stored.max(axis=0), tree.pmax[group])
                        self.assertEqual(tree.ends, sorted(tree.ends))
                self.assertEqual(candidates[2], candidates[0] & candidates[1])
                self.assertEqual(trees[0].members, trees[1].members)
                self.assertEqual(trees[0].members, trees[2].members)
            self.assertGreater(trees[2].pivot_tests, 0)
            self.assertLess(trees[2].box_tests, trees[0].box_tests)
            self.assertEqual(trees[2].pivot_queries, len(coords)*4)

    def test_identical_pivots_and_insert_without_query(self):
        features = np.zeros((16, 1, 1))
        tree = PivotBlocks(features, 2, 1., 1., capacity=2, pivots=2)
        for i in range(12):
            tree.insert(i)
        ids, skips = tree.query(12)
        self.assertEqual(skips, 0)
        np.testing.assert_array_equal(sorted(ids), np.arange(12))
        self.assertEqual(tree.pivot_queries, 13*2)
        tree.query(12)
        self.assertEqual(tree.pivot_queries, 13*2)

    def test_warm_start_has_no_future_queries(self):
        coords = np.zeros((4, 6, 3))
        row, = pivot_diagnostics(coords, 4, [.8])
        self.assertEqual(row["query_to_pivot_rejectable"], 0)
        self.assertIsNone(row["pivot_dist_median"])

    def test_full_decision_stream(self):
        rng = np.random.default_rng(13)
        coords = rng.normal(size=(61, 9, 3))
        coords[::4] = coords[0]
        reference = replay(coords, "scan", 3, 4, .8)
        for mode in ("box", "pivot", "both"):
            actual = replay(coords, mode, 3, 4, .8)
            self.assertEqual(actual["sha256"], reference["sha256"])


if __name__ == "__main__":
    unittest.main()
