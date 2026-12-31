import itertools
import unittest

import numpy as np

from benchmarks.consensus_bounds import maximum_clique,graph_bounds


class CliqueProofTest(unittest.TestCase):
    def test_matches_exhaustive_small_graphs(self):
        rng=np.random.default_rng(878)
        for n in range(1,10):
            for _ in range(10):
                adj=[0]*n
                for i,j in itertools.combinations(range(n),2):
                    if rng.random()<.45:
                        adj[i]|=1<<j;adj[j]|=1<<i
                found=maximum_clique(adj)
                exact=max(len(s) for k in range(1,n+1) for s in itertools.combinations(range(n),k)
                          if all(adj[i]&(1<<j) for i,j in itertools.combinations(s,2)))
                self.assertEqual(len(found),exact)
                self.assertTrue(all(adj[i]&(1<<j) for i,j in itertools.combinations(found,2)))

    def test_unknown_edge_can_change_group_size(self):
        e={(0,1):'A',(0,2):'A',(1,2):'U'}
        lo,hi=graph_bounds(e,['a','b','b'],False)
        self.assertEqual((len(lo),len(hi)),(2,3))
        lo,hi=graph_bounds(e,['a','b','b'],True)
        self.assertEqual((len(lo),len(hi)),(2,2))
