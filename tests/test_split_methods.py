import unittest
import numpy as np

import metrictm
from benchmarks import test_split as study
from benchmarks.certificate_audit import B, Q, lower_bound, scale_interval, upper_bound


class BatchMethods(unittest.TestCase):
    def test_scalar_agreement(self):
        rng = np.random.default_rng(15)
        x,y = rng.normal(size=(2,12,10,3))
        z = study.fit(x,y,np.ones((1,10,1)))
        scores = study.refinement(x,y,1.,study.sites(z,y,1.))
        for a,b,c,s in zip(x,y,z,scores):
            ref = metrictm.fit(a,b)
            np.testing.assert_allclose(c,ref,atol=1e-13)
            self.assertAlmostEqual(s,metrictm.refine(a,b,1.,ref),places=12)

    def test_triplet_upper(self):
        x = np.array([[0,0,0],[1,0,0],[.5,np.sqrt(3)/2,0]])
        coords = np.stack([x,100*x])
        ub, = study.triplets(coords,[0],[1],1.,73)
        self.assertLess(ub,.5)
        np.testing.assert_allclose(ub,1-2/3*(99**2/(4+99**2)))
        self.assertLess(metrictm.score(coords[0],coords[1],1.),ub)

    def test_policies_and_scales(self):
        rng = np.random.default_rng(23)
        coords = rng.normal(size=(12,9,3))
        for tau in [.5,.8,.9]:
            results = [study.run(coords,1.,tau,5,m)[0] for m in
                       ['screen_first','fit_first','exhaustive']]
            for decisions in results[1:]:
                np.testing.assert_array_equal(decisions,results[0])
        for length,expected in [(11,.3),(12,.4),(16,.5),(20,.6),(24,.7),(29,.7),
                                (30,.6*np.sqrt(29.5)-2.5)]:
            self.assertAlmostEqual(study.rna_scale(length),expected)

    def test_integer_enclosures_on_two_sites(self):
        edges = np.array([[[0,1]]])
        for gap in (0, 500, 3464, 3465, 30000, 10**6):
            x = np.array([[0,0,0],[Q,0,0]],dtype=np.int64)
            y = np.array([[0,0,0],[Q+gap,0,0]],dtype=np.int64)
            dl,du = scale_interval(2)
            # Perturb both endpoints within the source-decimal rounding cells.
            xx,yy = x.astype(float),y.astype(float)
            xx[1,0] += .49
            yy[1,0] -= .49
            true_gap = abs(xx[1,0]-yy[1,0])
            exact = 1-float(metrictm.two_point_penalty(true_gap/dl))/2
            lower,_,_ = lower_bound(x,y,np.eye(3),np.zeros(3),dl)
            self.assertLessEqual(lower/(2*B),metrictm.score(xx/Q,yy/Q,dl/Q))
            self.assertGreaterEqual(upper_bound(x,y,edges,du)/(2*B),exact)
        for n in range(1,200):
            a,b = scale_interval(n)
            self.assertLessEqual(a/Q,study.rna_scale(n)+1e-14)
            self.assertGreaterEqual(b/Q,study.rna_scale(n)-1e-14)
