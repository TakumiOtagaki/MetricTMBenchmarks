import unittest

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform

from benchmarks.residual_layers import (
    GRID, _integer_grid_num, _complete_layer_levels, _evaluate_batch, benchmark, layer_upper, integer_tree_upper,
)
from metrictm import two_point_penalty


class ResidualLayerTest(unittest.TestCase):
    def test_three_residue_example_breaks_half_ceiling(self):
        # Similar equilateral triangles whose sides differ by 8d.
        vertices = np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
        d = np.sqrt(2.)
        gaps = squareform(np.abs(pdist(9 * vertices) - pdist(vertices)) / d)
        np.testing.assert_allclose(layer_upper(gaps), 19/51)
        self.assertLess(layer_upper(gaps, "grid"), .5)
        self.assertGreater(1 - two_point_penalty(np.array(8.))/3, 2/3)

    def test_tree_approaches_universal_floor(self):
        for n in (3,5,10,30):
            x = np.arange(n,dtype=float)
            for tau in (.49,.36) if n==3 else (.3,.49):
                alpha = 1+2*np.sqrt(n*(1-tau)/(n*tau-1)) + .1
                gaps = (alpha-1)*abs(x[:,None]-x)
                bound = layer_upper(gaps)
                self.assertGreaterEqual(bound,1/n)
                self.assertLess(bound,tau)

    def test_two_site_relaxation_and_equality(self):
        for s in [0, .5, 2/np.sqrt(3), 2, 16]:
            gaps = np.array([[0., s], [s, 0.]])
            optimum = 1 - two_point_penalty(np.array(s))/2
            self.assertGreaterEqual(layer_upper(gaps) + 1e-14, optimum)
            self.assertGreaterEqual(layer_upper(gaps, "grid") + 1e-14, optimum)
        gaps = np.full((4, 4), 2.)
        np.fill_diagonal(gaps, 0)
        # Equal gap at the grid radius is not a strict conflict.
        self.assertEqual(layer_upper(gaps, "grid", [1]), 1.)
        self.assertEqual(layer_upper(gaps), 1 - 3*.5/4)
        self.assertEqual(layer_upper(np.zeros((1, 1))), 1.)

    def test_complete_linkage_agrees_with_independent_library(self):
        rng = np.random.default_rng(362)
        for n in [2, 3, 4, 9, 30]:
            for _ in range(8):
                gaps = rng.uniform(0, 20, size=n*(n-1)//2)
                heights = linkage(gaps.max()-gaps, method="complete")[:, 2]
                expected = np.sort(gaps.max()-heights)
                actual = np.sort(_complete_layer_levels(squareform(gaps)))
                np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)

    def test_every_admissible_residual_vector_and_feasible_pose(self):
        # Any vector satisfying all pair constraints supports the proof, even
        # if it does not correspond to a rigid motion of physical coordinates.
        rng = np.random.default_rng(99)
        for n in (3, 5, 8, 17):
            for _ in range(20):
                u = rng.exponential(2., n)
                scale = rng.random((n, n))
                gaps = np.maximum(scale, scale.T) * (u[:, None] + u)
                np.fill_diagonal(gaps, 0.)
                score = np.mean(1/(1+u*u))
                for method in ("complete", "grid", "anchor"):
                    self.assertLessEqual(score, layer_upper(gaps, method) + 1e-12)
                x = rng.normal(size=(n, 3))
                y = rng.normal(size=(n, 3)) * 5
                gaps = squareform(np.abs(pdist(x) - pdist(y)))
                for _ in range(4):
                    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                    rot[:, 0] *= np.linalg.det(rot)
                    z = x@rot + rng.normal(size=3)
                    score = np.mean(1/(1+np.sum((z-y)**2, axis=1)))
                    self.assertLessEqual(score, min(layer_upper(gaps, m) for m in ("grid", "complete", "anchor")))

    def test_batch_matches_public_api_and_labels(self):
        rng = np.random.default_rng(123)
        coords = rng.normal(size=(14, 9, 3)) * rng.uniform(1, 15, (14, 1, 1))
        coords[::5] = coords[0]
        d = .9
        distances = np.stack([pdist(m) for m in coords])
        i, j = np.triu_indices(len(coords), 1)
        base, _ = benchmark(coords, d, .5, "baseline")
        for modeid, mode in [(0, "complete"), (1, "grid"), (2, "anchor")]:
            expected = [layer_upper(squareform(abs(a-b)/d), mode)
                        for a, b in zip(distances[i], distances[j])]
            np.testing.assert_allclose(_evaluate_batch(distances, i, j, 9, d, modeid, GRID),
                                       expected)
            labels, r = benchmark(coords, d, .5, mode)
            np.testing.assert_array_equal(labels == 1, base == 1)
            self.assertGreater(r["additional_reject"], 0)
            self.assertTrue(np.all(labels[base == -1] == -1))

    def test_anchor_grid_refinement_is_monotone(self):
        rng = np.random.default_rng(77)
        for n in (4, 7, 12):
            s = squareform(rng.uniform(0, 7, n*(n-1)//2))
            coarse = layer_upper(s, "anchor", [.5, 1., 2., 4.])
            fine = layer_upper(s, "anchor", [.25, .5, .75, 1., 1.5, 2., 3., 4.])
            self.assertLessEqual(fine, coarse + 1e-12)
            # Exact star relaxation cannot exceed a feasible sampled residual
            # profile for its specific anchor and within-bin minimum.
            for t in np.linspace(0, 5, 126):
                row_loss = np.maximum(t, s-t)**2
                vals = (row_loss / (1 + row_loss)).sum(axis=1)
                self.assertGreaterEqual(fine+1e-12, 1-vals.min()/n)

    def test_integer_half_certificate(self):
        vertices = 10000*np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        upper, den = integer_tree_upper(vertices, 9*vertices, 14143)
        self.assertLess(2*upper, den)
        self.assertGreaterEqual(upper/den, 19/51)
        same, den = integer_tree_upper(vertices, vertices, 10000)
        self.assertEqual(same, den)

    def test_integer_grid_strict_edges_and_exact_weights(self):
        gaps = np.full((3,3), 8, dtype=np.int64)
        np.fill_diagonal(gaps, 0)
        # A one-step grid t=4 has Q(4)=16/17. An edge at 2t is not used.
        self.assertEqual(_integer_grid_num(gaps,np.array([8]),np.array([16]),17),51)
        self.assertEqual(_integer_grid_num(gaps,np.array([7]),np.array([16]),17),19)

    def test_reject_bad_inputs(self):
        for arr in [np.array([[1.]]), np.array([[0., 2.], [1., 0.]]),
                    np.array([[-1.]]), np.empty((0, 0))]:
            with self.assertRaises(ValueError):
                layer_upper(arr)
        for grid in [[0], [2, 1], [np.nan], []]:
            with self.assertRaises(ValueError):
                layer_upper(np.zeros((3, 3)), "grid", grid)


if __name__ == "__main__":
    unittest.main()
