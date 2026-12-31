import itertools
import unittest

import numpy as np

from benchmarks.residual_cut import bound


class ResidualCutTest(unittest.TestCase):
    def test_all_feasible_residuals_dominate_flow(self):
        levels=np.array([1,2,4,7])
        gaps=np.array([[0,4,3],[4,0,6],[3,6,0]])
        num,den,_=bound(gaps,1,levels,1)
        self.assertGreater(num,0)
        for r in itertools.product(np.arange(0,9,.5),repeat=3):
            if all(r[i]+r[j]>=gaps[i,j] for i,j in itertools.combinations(range(3),2)):
                actual=sum(v**2/(1+v**2) for v in r)/3
                self.assertLessEqual(num/den,actual+1e-12)

    def test_no_disagreement(self):
        num,_,_=bound(np.zeros((4,4),dtype=int),1)
        self.assertEqual(num,0)
