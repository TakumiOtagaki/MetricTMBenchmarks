import unittest
from math import sqrt

import numpy as np

from benchmarks.gap_trace import PREC, edge_cost, pose_score, rotation


class GapTraceTests(unittest.TestCase):
    def test_rotation_and_scale(self):
        p = np.array([1, 0, 0, 1], dtype=object)
        matrix = rotation(p)
        np.testing.assert_array_equal(matrix.T @ matrix, np.eye(3) * 4)
        x = np.array([[1, 0, 0], [0, 1, 0]], dtype=object) * PREC
        shift = np.array([1, 2, 3], dtype=object)
        y = np.array([[1, 3, 3], [0, 2, 3]], dtype=object) * PREC
        for k in (1, -2, 10**10):
            self.assertEqual(pose_score((x, y), k*p, shift, 1, PREC), PREC)
        y[0, 0] += PREC
        self.assertEqual(pose_score((x, y), p, shift, 1, PREC), 3*PREC//4)

    def test_edge_rounding(self):
        for m in [0, 1, 1154, 1155, 1500, 3000]:
            x = np.array([[0, 0, 0], [m*PREC//1000, 0, 0]], dtype=object)
            value = edge_cost(x, x*0, 0, 1, PREC)/PREC
            s = m/1000
            exact = (2*s*s/(4+s*s) if s <= 2/sqrt(3)
                     else (3-sqrt(1+4/s**2))/2)
            self.assertLessEqual(value, exact+1e-15)
            self.assertAlmostEqual(value, exact, places=10)
