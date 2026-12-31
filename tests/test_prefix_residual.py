import unittest
from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np

from benchmarks.prefix_residual import reachable
from benchmarks.prefix_branch import classify
from benchmarks.prefix_source import prefix_converse


class PrefixResidualTest(unittest.TestCase):
    def test_matches_exhaustive_bins(self):
        rng = np.random.default_rng(26)
        # Denominator divisible by each bin denominator 1,...,5.
        denominator = 60
        for bins in (3, 4, 6):
            for n in (2, 4):
                for _ in range(8):
                    ec = [0, *np.sort(rng.integers(0, 140, size=n)).tolist()]
                    rows = []
                    for path in combinations_with_replacement(range(bins), n):
                        s = Fraction()
                        ok = True
                        for k, b in enumerate(path, start=1):
                            s += (Fraction(denominator * (b + 1), bins - b - 1)
                                  if b < bins - 1 else max(ec))
                            ok &= s >= ec[k]
                        if ok:
                            rows.append(sum(path))
                    self.assertTrue(rows)
                    first = min(rows)
                    self.assertTrue(reachable(ec, denominator, bins, first))
                    if first > 0:
                        self.assertFalse(reachable(ec, denominator, bins, first - 1))

    def test_nonconvex_ordinates_strengthen_the_integrated_bound(self):
        # E_2 = 11/20 lies above the segment joining E_1=0 to E_3=33/40.
        # Integrated loss = 66/113 < 3/5. The sorted-prefix minimum is
        # min(2 f(11/20), 3 f(11/40)) = 11/17 > 3/5.
        status,nodes,_=classify([0,0,22,33],40)
        self.assertEqual(status,'reject')
        self.assertGreater(nodes,1)
        self.assertLess(Fraction(66,113),Fraction(3,5))
        self.assertGreater(Fraction(11,17),Fraction(3,5))

    def test_sorted_source_converse_replays_without_a_fit(self):
        x=np.array([[0,0,0],[10000,0,0],[0,10000,0],[0,0,10000]])
        status,_,record=prefix_converse(x,x,10000,17)
        self.assertEqual(status,'feasible')
        replay=prefix_converse(x,x,10000,21,record)
        self.assertEqual(replay[0],'feasible')
        malformed=[record[0],['0']*4]
        with self.assertRaises(ArithmeticError):
            prefix_converse(x,x,10000,21,malformed)

    def test_actual_residuals_never_excluded(self):
        rng = np.random.default_rng(29)
        for _ in range(35):
            z = np.sort(rng.exponential(size=6))
            curve = np.floor(10007 * np.r_[0., np.cumsum(z)]).astype(int)
            for bins in (31, 64):
                cutoff = int(np.floor(bins * np.sum(z / (z + 1))))
                self.assertTrue(reachable(curve, 10007, bins, cutoff))


if __name__ == '__main__':
    unittest.main()
