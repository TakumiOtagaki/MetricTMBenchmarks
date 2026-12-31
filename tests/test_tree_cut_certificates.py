import unittest

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from benchmarks.long_rna_tree_certainty import partitions, maximal_clique_partitions


class CompleteLinkageIntervals(unittest.TestCase):
    def test_true_partition_survives_rounding_and_commutation(self):
        rng=np.random.default_rng(401)
        for _ in range(120):
            n=7
            vector=rng.choice(1000,n*(n-1)//2,replace=False)+1
            d=squareform(vector)
            adj=d<=550
            z=linkage(vector,method='complete')
            labels=fcluster(z,550,criterion='distance')
            truth=tuple(sorted(tuple(np.flatnonzero(labels==k)) for k in set(labels)))
            for uncertainty in (0,50,250):
                upper=d+uncertainty
                lower=np.maximum(0,d-uncertainty)
                for commute in (False,True):
                    allowed=partitions(range(n),adj,lower,upper,commute)
                    self.assertIn(truth,allowed)
                    if uncertainty==0:
                        self.assertEqual(len(allowed),1)
            self.assertIn(truth,maximal_clique_partitions(range(n),adj))
