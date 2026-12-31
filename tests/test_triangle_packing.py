import unittest
import numpy as np
from scipy.spatial.distance import pdist,squareform
from benchmarks.trimmed_envelope import envelope_loss,trim_only,trimmed_curve,packing,incidence
from benchmarks.triangle_packing import assignment_prices,group_values,packed,triangles
from metrictm import two_point_penalty


class TrianglePackingTest(unittest.TestCase):
    def test_closed_formula_and_cut_generation(self):
        rng=np.random.default_rng(962)
        for n in (4,7,12):
            x,y=rng.normal(size=(2,n,3))
            a,b=squareform(pdist(x)),squareform(pdist(y))
            tri=triangles(n)
            actual=group_values(a,b,tri)
            expected=[]
            for ids in tri:
                e=trimmed_curve(x[ids],y[ids])[0]
                expected.append(max(envelope_loss(e),trim_only(e)))
            np.testing.assert_allclose(actual,expected,atol=1e-8)
            ew=two_point_penalty(abs(a-b))
            v,dual=assignment_prices(ew)
            np.testing.assert_allclose(dual.sum(),v)
            self.assertTrue(np.all(dual[:,None]+dual>=ew-1e-10))
            i,j=np.triu_indices(n,1)
            inc=incidence(n,list(zip(i,j))+list(tri))
            full=packing(np.r_[ew[i,j],actual],inc)
            _,upper,_,_,done,*_=packed(a,b,rounds=100)
            self.assertTrue(done)
            self.assertAlmostEqual(upper,1-full/n,places=7)


if __name__=='__main__':
    unittest.main()
