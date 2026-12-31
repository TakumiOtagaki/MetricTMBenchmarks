import unittest
import numpy as np

from benchmarks.adaptive_shards import AdaptiveChoice
from benchmarks.shard_search import ShardIndex


class AdaptiveShardsTest(unittest.TestCase):
    def test_causal_probes_preserve_labels_and_charge_rebuilds(self):
        rng=np.random.default_rng(704)
        n,length=61,10
        features=np.full((n,2,length//2),np.nan)
        poses=np.full((n,length,3),np.nan)
        adaptive=AdaptiveChoice(features,poses,1.,.8,2,4,first=8,window=4)
        scan=ShardIndex(features,poses,1.,.8,'scan',2,4)
        for i in range(n):
            features[i]=rng.uniform(0,6,features.shape[1:])
            poses[i]=rng.normal(size=(length,3))
            expected=scan.query(poses[i],features[i],True)
            actual=adaptive.query(poses[i],features[i],True)
            np.testing.assert_array_equal(actual[2],expected[2])
            adaptive.insert(i)
            scan.insert(i)
        self.assertEqual([v[0] for v in adaptive.events],[8,16,32])
        self.assertEqual(adaptive.probe_queries,12)
        self.assertGreater(sum(s.nbytes() for s in adaptive.shards),0)


if __name__=='__main__':
    unittest.main()
