import unittest

import numpy as np

from benchmarks.pseudometric import MatchingGeometry
from metrictm import fit, matching_features, matching_upper, score


class MatchingGeometryTests(unittest.TestCase):
    def test_two_sites_including_scale_extremes(self):
        g = MatchingGeometry(2, 1, [[(0, 1)]])
        # On the small-gap branch rho is the endpoint discrepancy split equally.
        for gap in [0., 1e-200, .4, 1.]:
            rho = g.distance([0.], [gap])
            expected = gap / np.hypot(2, gap)
            np.testing.assert_allclose(rho, expected, atol=0, rtol=3e-15)
        critical = 2 / np.sqrt(3)
        grid = np.r_[0., critical-1e-7, critical, critical+1e-7, 2., 1e160, 1e308]
        values = g.distance(np.zeros((len(grid), 1)), grid[:, None])
        self.assertTrue(np.all(np.diff(values) >= 0))
        self.assertLess(values[3] - values[1], 2e-7)
        self.assertAlmostEqual(values[2], .5)
        self.assertAlmostEqual(values[-1], 1 / np.sqrt(2))
        self.assertAlmostEqual(MatchingGeometry(2, 1e-300, [[(0, 1)]]).distance([0], [1e300]),
                               1 / np.sqrt(2))
        # On the asymmetric branch s=2, the exact optimal product is 3-sqrt(8).
        p = 3 - np.sqrt(8)
        optimal_score = 1 / (2*(1-p))
        self.assertAlmostEqual(values[4]**2, 1-optimal_score)

    def test_symmetry_triangle_domination_and_rigid_invariance(self):
        rng = np.random.default_rng(20261207)
        for length in [3, 4, 17]:
            matchings = np.stack([rng.permutation(length)[:length//2*2].reshape(-1, 2)
                                  for _ in range(8)])
            g = MatchingGeometry(length, .7, matchings)
            coords = rng.normal(size=(24, length, 3))
            features = g.features(coords)
            dist = g.distance(features[:, None, :], features[None, :, :])
            self.assertTrue(np.all(dist >= 0))
            np.testing.assert_array_equal(np.diag(dist), np.zeros(len(coords)))
            np.testing.assert_array_equal(dist, dist.T)
            for pivot in range(len(coords)):
                self.assertTrue(np.all(dist <= dist[:, pivot: pivot+1] + dist[pivot] + 1e-14))
            rotation = np.array([[0,1,0], [0,0,1], [1,0,0]])
            np.testing.assert_allclose(g.features(coords @ rotation + 10), features, atol=1e-14)
            for i in range(1, len(coords)):
                x, y = coords[0], coords[i]
                for pose in [x, fit(x, y), x @ rotation + 4]:
                    self.assertLessEqual(dist[0, i], np.sqrt(1-score(pose, y, g.d))+1e-14)
                a,b = (matching_features(z, matchings) for z in (x, y))
                self.assertAlmostEqual(dist[0, i]**2, 1-matching_upper(a,b,length,g.d))

    def test_boxes_duplicate_edges_and_empty_matching(self):
        g = MatchingGeometry(5, 2, [[], [(0, 1)], [(1, 0), (3, 4)]])
        self.assertEqual(g.edges.tolist(), [[0, 1], [3, 4]])
        points = np.array([[2., 5.], [3., 5.5], [4., 6.]])
        queries = np.array([[3., 5.], [9., 1.]])
        lower = g.box_lower_bound(queries, points.min(0), points.max(0))
        self.assertEqual(lower[0], 0.)
        for p in points:
            self.assertTrue(np.all(lower <= g.distance(queries, p)+1e-14))
        np.testing.assert_allclose(g.box_lower_bound(queries, points[1], points[1]),
                                   g.distance(queries, points[1]))
        zero = MatchingGeometry(1, 1., [[]])
        np.testing.assert_array_equal(zero.distance(zero.features(np.zeros((3,1,3))), []), [0]*3)

    def test_zero_distance_between_noncongruent_models(self):
        x = np.vstack([np.zeros(3), np.eye(3)])
        y = x * [1, 1, -1]
        all_edges = [[(i,j)] for i in range(4) for j in range(i)]
        g = MatchingGeometry(4, 1, all_edges)
        self.assertEqual(g.distance(g.features(x), g.features(y)), 0.)
        self.assertLess(np.linalg.det(np.linalg.solve(x[1:]-x[0], y[1:]-y[0])), 0.)

    def test_invalid_inputs(self):
        for bad in [[], [[(0, 0)]], [[(0, 1), (1, 2)]], [[(-1, 2)]], [[(0, 3)]],
                    [[(0., 1.)]]]:
            with self.assertRaises(ValueError):
                MatchingGeometry(3, 1, bad)
        g = MatchingGeometry(2, 1, [[(0, 1)]])
        for value in [[], [-1], [np.inf], [np.nan]]:
            with self.assertRaises(ValueError):
                g.distance(value, [1])
        with self.assertRaises(ValueError):
            g.box_lower_bound([1], [2], [1])
        with self.assertRaises(ValueError):
            g.features(np.zeros((2, 2)))
