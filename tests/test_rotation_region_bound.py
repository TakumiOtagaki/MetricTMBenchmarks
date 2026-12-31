"""Numerical checks of the bounds in Section 2.4.2 and Supplementary Section 4.2."""

from fractions import Fraction
from itertools import product
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


def rotations(points):
    # SciPy normalizes its input and expects the scalar component last.
    return Rotation.from_quat(points[:, [1, 2, 3, 0]]).as_matrix()


def lengths(vectors):
    return np.linalg.norm(vectors, axis=-1)


def two_residue_bound(s):
    p = 2 / (s*s + 2 + s*np.sqrt(s*s + 4))
    return np.where(s <= 2 / np.sqrt(3), 2*s*s / (4+s*s), (1-2*p) / (1-p))


class RotationRegionTest(unittest.TestCase):
    def test_sixty_degree_example(self):
        # s=3/2 gives sqrt(s^2+4)=5/2 in the second branch of w.
        s = Fraction(3, 2)
        p = 2 / (s*s + 2 + s*Fraction(5, 2))
        w = (1 - 2*p) / (1 - p)
        self.assertEqual(1 - w/2, Fraction(2, 3))
        self.assertAlmostEqual(two_residue_bound(1.5).item(), float(w))

    def test_rotation_boxes(self):
        rng = np.random.default_rng(2300)
        for axis, depth in product(range(4), range(10)):
            with self.subTest(axis=axis, depth=depth):
                self.check_boxes(rng, axis, depth)

    def check_boxes(self, rng, axis, depth):
        n = 512
        h = 2.0 ** (-depth)
        cells = rng.integers(2**depth, size=(n, 3))
        centres = np.insert(-1 + (2*cells+1)*h, axis, 1.0, axis=1)
        offsets = rng.uniform(-1, 1, (n, 3))
        offsets[:8] = list(product([-1.0, 1.0], repeat=3))
        offsets[8] = 0.0
        points = centres + np.insert(offsets, axis, 0.0, axis=1)*h
        rho = np.minimum(2, 2*np.sqrt(3)*h / lengths(centres))
        R, R0 = rotations(points), rotations(centres)
        errors = np.linalg.norm(R-R0, ord=2, axis=(1, 2))
        np.testing.assert_array_less(errors, rho+1e-12)

        # Pair consecutive sites, including some zero-length segments.
        X, Y = rng.normal(size=(2, n, 8, 3))
        X[:5, 0] = X[:5, 1]
        t = rng.normal(size=(n, 1, 3))
        d = rng.uniform(0.2, 3, (n, 1))
        v = X[:, ::2] - X[:, 1::2]
        target = Y[:, ::2] - Y[:, 1::2]
        s = abs(lengths(v) - lengths(target)) / d
        discrepancy = lengths(np.einsum('nij,nkj->nki', R0, v) - target)
        regional = np.maximum(s, (discrepancy - rho[:, None]*lengths(v)) / d)
        u = lengths(np.einsum('nij,nkj->nki', R, X) + t - Y) / d
        np.testing.assert_array_less(regional, u[:, ::2] + u[:, 1::2] + 1e-12)

        score = (1 / (1 + u*u)).mean(axis=1)
        upper = 1 - two_residue_bound(regional).sum(axis=1)/8
        original = 1 - two_residue_bound(s).sum(axis=1)/8
        np.testing.assert_array_less(score, upper + 1e-12)
        np.testing.assert_array_less(upper, original + 1e-12)
