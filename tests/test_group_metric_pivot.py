import unittest

import numpy as np

from benchmarks.group_metric_pivot import signature


class GroupEnvelopeDistances(unittest.TestCase):
    def test_reflected_tetrahedron_separates(self):
        x=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],dtype=float)
        vals=signature(np.stack((x,-x)),x)
        self.assertLess(vals[0],1e-7)
        self.assertAlmostEqual(vals[1]**2,16/17,places=12)

    def test_anchor_example_has_exact_half_envelope(self):
        for n in (2,3,5,8):
            anchors=np.arange(n,dtype=float)-(n-1)/2
            anchors/=2*np.linalg.norm(anchors)
            x=np.zeros((n+1,3))
            x[:-1,0]=anchors
            x[-1,0]=n
            y=x.copy()
            y[-1,0]=-n
            self.assertAlmostEqual(signature(x[None],y)[0]**2,.5,places=11)

    def test_group_metric_triangle_on_random_traces(self):
        rng=np.random.default_rng(20261207)
        coords=rng.normal(size=(8,5,3))
        distances=np.stack([signature(coords,v) for v in coords])
        np.testing.assert_allclose(distances,distances.T,atol=1e-7)
        np.testing.assert_allclose(np.diag(distances),0,atol=1e-7)
        for i in range(len(coords)):
            self.assertTrue(np.all(distances<=distances[:,i,None]+distances[i,None,:]+1e-7))


if __name__=='__main__':
    unittest.main()
