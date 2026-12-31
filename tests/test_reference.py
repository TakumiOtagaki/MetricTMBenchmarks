import unittest

import numpy as np
from scipy.optimize import minimize_scalar

import metrictm as tm


class Reference(unittest.TestCase):
    def test_two_sites(self):
        for s in [0.,1e-4,.8,2/np.sqrt(3)-1e-8,2/np.sqrt(3),2/np.sqrt(3)+1e-8,2.,10.,100.]:
            def objective(u):
                return -1/(1+u*u)-1/(1+(s-u)**2)
            # Grid the full feasible interval; polish each sampled local maximum.
            u = np.linspace(0,s,2001)
            v = objective(u)
            best = min(v)
            if s:
                for i in np.where((v[1:-1]<=v[:-2]) & (v[1:-1]<=v[2:]))[0]+1:
                    best = min(best,minimize_scalar(objective,bounds=(u[i-1],u[i+1]),
                                                     method='bounded').fun)
                best = min(best,minimize_scalar(objective,bounds=(0,u[1]),method='bounded').fun)
            self.assertAlmostEqual(float(tm.two_point_penalty(s)),2+best,places=9)

    def test_rigid(self):
        x = np.vstack((np.eye(3),np.zeros(3)))
        for y in [x, x[:,[1,2,0]]+3]:
            np.testing.assert_allclose(tm.fit(x,y),y,atol=1e-14)
        self.assertLess(tm.score(tm.fit(x,-x),-x,1),1)
        self.assertAlmostEqual(tm.score(tm.fit(x,-x),-x,1),tm.score(tm.fit(-x,x),x,1))

    def test_intervals(self):
        # Two-site lengths 1, 1.1, 1.2; all differences on equal-split branch.
        exact = lambda gap: 1/(1+(gap/2)**2)
        for err in [0.,.01,.5]:
            interval = lambda s: np.array([[max(0,s-err),min(1,s+err)]])
            lo, hi = tm.pivot_bounds(interval(exact(.1)),interval(exact(.2)))
            self.assertLessEqual(lo,exact(.1)+1e-14)
            self.assertGreaterEqual(hi,exact(.1)-1e-14)
        self.assertGreater((1-exact(.02))**.75,2*(1-exact(.01))**.75)

    def test_random_bounds(self):
        rng = np.random.default_rng(24)
        for length in range(2,15):
            x,y = rng.normal(size=(2,length,3))
            edges = rng.permutation(length)[:length//2*2].reshape(1,-1,2)
            ub = tm.matching_upper(tm.matching_features(x,edges),tm.matching_features(y,edges),length,1)
            pose = tm.fit(x,y)
            self.assertLessEqual(tm.score(pose,y,1),tm.refine(x,y,1,pose))
            self.assertLessEqual(tm.refine(x,y,1,pose),ub+1e-14)

    def test_invalid(self):
        x = np.eye(3)
        for y,d in [(x[:1],1),(x,0),(x*np.nan,1),(x,float('inf'))]:
            with self.assertRaises(ValueError):
                tm.score(x,y,d)
        with self.assertRaises(ValueError):
            tm.score(x[:0],x[:0],1)
