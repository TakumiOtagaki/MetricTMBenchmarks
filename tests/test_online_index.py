import unittest

import numpy as np

from benchmarks.online_index import IntervalGroups, replay


class OnlineIndexTest(unittest.TestCase):
    def test_interval_decisions_after_insertions_and_splits(self):
        rng = np.random.default_rng(135)
        features = rng.uniform(0, 20, size=(81, 8, 4))
        groups = IntervalGroups(5, features)
        for i, value in enumerate(features):
            if i:
                candidates = groups.candidates(value, .5, 8, .8)
                self.assertEqual(len(set(candidates)), len(candidates))
                self.assertTrue(all(0 <= k < i for k in candidates))
                for group, members in enumerate(groups.members):
                    np.testing.assert_array_less(groups.low[group]-1e-12, features[members].min(axis=0))
                    np.testing.assert_array_less(features[members].max(axis=0), groups.high[group]+1e-12)
                self.assertEqual(sorted(k for ids in groups.members for k in ids), list(range(i)))
            groups.insert(i)

    def test_ties_duplicates_and_disjoint_scale_clusters(self):
        rng = np.random.default_rng(17)
        base = rng.normal(size=(13, 3))
        stream = np.stack([base*scale for scale in (1, 30, 2, 30, 50, 1)*5])
        flat = replay(stream, 19, 0, .8)
        indexed = replay(stream, 19, 4, .8)
        self.assertEqual(flat['sha256'], indexed['sha256'])
        self.assertGreater(indexed['accepted'], 0)
        self.assertGreater(indexed['skipped'], 0)
