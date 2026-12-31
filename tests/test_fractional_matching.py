import unittest

import numpy as np
from scipy.optimize import linprog

from benchmarks.fractional_matching import EdgeSet, full_edges, upper_bound


class FractionalMatchingTests(unittest.TestCase):
    def test_complete_triangle_and_sparse_triangle_with_isolates(self):
        for n in [3, 7]:
            graph = EdgeSet(n, [[0,1], [0,2], [1,2]])
            w = np.ones(3)
            cert = graph.fractional(w)
            self.assertEqual(cert.shortfall(w), 1.5)
            self.assertEqual(graph.greedy(w).shortfall(w), 1.)
            np.testing.assert_array_equal(cert.twice, [1,1,1])

    def test_assignment_matches_independent_linear_program(self):
        rng = np.random.default_rng(17)
        for n in range(2, 12):
            edges = full_edges(n)
            for density in [0., .35, 1.]:
                kept = edges[rng.random(len(edges)) < density]
                g = EdgeSet(n, kept)
                w = rng.random(len(kept))
                cert = g.fractional(w)
                used = g.edges[cert.ids]
                degree = np.bincount(used.ravel(), weights=np.repeat(cert.twice,2), minlength=n)
                self.assertTrue(np.all(degree <= 2))
                self.assertTrue(np.all(np.isin(cert.twice, [1,2])))
                if len(w):
                    incidence = np.zeros((n, len(w)))
                    incidence[kept.T, np.arange(len(w))] = 1
                    result = linprog(-w, A_ub=incidence, b_ub=np.ones(n), bounds=(0,None), options={"threads": 1})
                    self.assertTrue(result.success)
                    self.assertAlmostEqual(cert.shortfall(w), -result.fun, places=10)
                else:
                    self.assertEqual(upper_bound(n,cert,w), 1.)

    def test_threshold_equality_is_retained(self):
        g = EdgeSet(4, [[0,1],[2,3]])
        w = np.full(2,.4)
        self.assertEqual(upper_bound(4,g.fractional(w),w),.8)

    def test_integral_greedy_can_lose_to_an_integral_alternative(self):
        g = EdgeSet(4, [[0,1], [0,2], [1,3]])
        w = np.array([.9,.8,.8])
        self.assertAlmostEqual(g.greedy(w).shortfall(w), .9)
        self.assertAlmostEqual(g.fractional(w).shortfall(w), 1.6)
