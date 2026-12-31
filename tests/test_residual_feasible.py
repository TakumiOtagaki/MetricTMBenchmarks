import unittest

import numpy as np
from scipy.spatial.distance import squareform

from benchmarks.residual_feasible import _order_cover,_quadratic_cover,relaxation_vector,verify_radii


class ResidualWitnessTest(unittest.TestCase):
    def test_quadratic_cover_two_sites(self):
        for s in [.1,2.,9.]:
            g=np.array([[0.,s],[s,0.]])
            for weights in ([1.,1.],[3.,7.]):
                inv=np.reciprocal(np.array(weights))
                ref=s*inv/inv.sum()
                np.testing.assert_allclose(_quadratic_cover(g,inv,12),ref)

    def test_feasible_after_short_sweeps_and_integer_rounding(self):
        rng=np.random.default_rng(425)
        for n in (3,7,22):
            g=squareform(rng.integers(0,11000,n*(n-1)//2))
            orders=np.stack([rng.permutation(n) for _ in range(3)])
            for r in [_order_cover(g/10000,orders[0]),
                      _quadratic_cover(g/10000,np.ones(n),1),
                      relaxation_vector(g/10000,orders,.8,5,10)]:
                self.assertTrue(np.all(r[:,None]+r>=g/10000-1e-12))
                score,den=verify_radii(g,np.ceil(r*10000),10000)
                self.assertLessEqual(score/den,np.mean(1/(1+r*r))+1e-12)
        with self.assertRaises(ValueError):
            verify_radii(np.array([[0,9],[9,0]]),[2,3],10000)


if __name__=='__main__':
    unittest.main()
