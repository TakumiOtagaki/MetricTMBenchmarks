from fractions import Fraction
import unittest

import numpy as np

from benchmarks.closest_leverage import affine_residuals, ceil_root, conditional_upper


class ClosestLeverageTests(unittest.TestCase):
    def test_projection_matches_explicit_fits(self):
        rng=np.random.default_rng(73)
        x=rng.integers(-15,17,(13,3))
        y=rng.integers(-15,17,(13,3))
        err,h=affine_residuals(x,y)
        a=np.column_stack((x,np.ones(len(x))))
        P=a@np.linalg.pinv(a)
        np.testing.assert_allclose(np.array(h,float),P.diagonal())
        np.testing.assert_allclose(np.array(err,float),np.square(P@y-y).sum(axis=1))
        self.assertEqual(sum(h),4)

    def test_random_planted_qualifying_poses(self):
        rng=np.random.default_rng(406)
        d=10**5
        for _ in range(24):
            x=rng.integers(-10*d,10*d,(19,3))
            y=x[:,[1,2,0]]+rng.integers(-d//15,d//15,(19,3))
            z=((x[:,[1,2,0]]-y)**2).sum(axis=1)
            witness=sum(Fraction(d*d,d*d+int(v)) for v in z)/len(z)
            upper=conditional_upper(x,y,d,d,witness)
            self.assertIsNotNone(upper)
            self.assertGreaterEqual(upper,witness)

    def test_weighted_iterations_with_multiple_units_of_deficit(self):
        rng=np.random.default_rng(405)
        d=10**4
        for _ in range(16):
            x=rng.integers(-10*d,10*d,(48,3))
            y=x[:,[1,2,0]]+rng.integers(-d//4,d//4,x.shape)
            z=((x[:,[1,2,0]]-y)**2).sum(axis=1)
            witness=sum(Fraction(d*d,d*d+int(v)) for v in z)/len(z)
            self.assertGreater(len(x)*(1-witness),1)
            upper=conditional_upper(x,y,d,d,witness)
            self.assertIsNotNone(upper)
            self.assertGreaterEqual(upper,witness)

    def test_ceiling_at_square(self):
        self.assertEqual([ceil_root(Fraction(25)+a) for a in
                          (Fraction(-1,101),0,Fraction(1,101))],[5,5,6])
