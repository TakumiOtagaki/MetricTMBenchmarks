import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.fractional_auction import adjacency, trial
from benchmarks.fractional_cascade import graph_arrays


class ThresholdAuctionTests(unittest.TestCase):
    def test_primal_and_dual_bracket_the_permutation_optimum(self):
        rng=np.random.default_rng(20261207)
        signs=set()
        for length in (2,3,7,15,33):
            for graph in graph_arrays(length,30,173)[1:]:
                off,cols=adjacency(length,graph)
                for scale in (1,19,19000):
                    w=np.zeros((length,length),dtype=np.int32)
                    for row in range(length):
                        for col in cols[off[row]:off[row+1]]:
                            w[row,col]=w[col,row]=rng.integers(scale+1)
                    rows,columns=linear_sum_assignment(w,maximize=True)
                    optimum=int(w[rows,columns].sum())
                    for limit in (0,optimum//2,optimum-1,optimum,optimum+3*length):
                        for eps in (1,max(1,scale//10)):
                            action=trial(w,off,cols,limit,limit-length,eps)
                            signs.add(action)
                            if action==1:
                                self.assertGreater(optimum,limit)
                            if action==-1:
                                self.assertLessEqual(optimum,limit-length)
        self.assertEqual(signs,{-1,0,1})


if __name__=='__main__':
    unittest.main()
