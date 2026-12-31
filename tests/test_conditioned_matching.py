import unittest
import numpy as np
from scipy.optimize import minimize_scalar
from benchmarks.conditioned_matching import _loss, _restricted, conditioned_loss, make_witness
from benchmarks.conditioned_search import full_witness_arrays, ranked_reject
from benchmarks.fractional_matching import EdgeSet, full_edges
from benchmarks.residual_layers import layer_upper


class ConditionedMatchingTest(unittest.TestCase):
    def test_exact_restricted_edge_against_independent_minimization(self):
        rng=np.random.default_rng(417)
        for s in [0.,.05,1.,2/np.sqrt(3),1.7,4.,20.,100.]:
            g=np.array([[0.,s],[s,0.]])
            if s:
                witness=make_witness(g,EdgeSet(2,full_edges(2)))
                w,u=witness[4][0],witness[5][0]
            else:
                w=u=0.
            for _ in range(35):
                a,b=rng.uniform(0,s+.01,size=2)
                v=_restricted(s,w,u,a,b,_loss(a),_loss(b))
                if a+b>=s:
                    ref=_loss(a)+_loss(b)
                else:
                    # Each side of the symmetric midpoint has <=1 local minimum.
                    spans=[a,max(a,min(s-b,s/2)),s-b]
                    fn=lambda t:_loss(t)+_loss(s-t)
                    ref=min(fn(a),fn(s-b))
                    for l,h in zip(spans,spans[1:]):
                        if h>l:
                            ref=min(ref,minimize_scalar(fn,bounds=(l,h),method='bounded',
                                                       options={'xatol':1e-12}).fun)
                self.assertAlmostEqual(v,ref,places=8)

    def test_pose_bound_dominance_and_grid_refinement(self):
        rng=np.random.default_rng(509)
        grid=np.linspace(.25,2,8)
        fine=np.linspace(.125,2,16)
        for n in (3,6,13):
            for _ in range(14):
                r=rng.exponential(.9,n)
                factor=rng.random((n,n))
                g=np.maximum(factor,factor.T)*(r+r[:,None])
                np.fill_diagonal(g,0.)
                w=make_witness(g,EdgeSet(n,full_edges(n)))
                old=1-np.dot(w[2],w[4])/n
                cheap=1-conditioned_loss(g,*w,grid,False)/n
                restricted=1-conditioned_loss(g,*w,grid,True)/n
                smaller=1-conditioned_loss(g,*w,fine,True)/n
                self.assertLessEqual(cheap,min(old,layer_upper(g,'anchor',grid))+1e-12)
                self.assertLessEqual(restricted,cheap+1e-12)
                self.assertLessEqual(smaller,restricted+1e-12)
                self.assertGreaterEqual(smaller+1e-12,np.mean(1/(1+r*r)))


    def test_ranked_anchors_preserve_feasible_residuals(self):
        rng=np.random.default_rng(329)
        grid=np.arange(1,17)/8
        for n in (4,7,10):
            for _ in range(6):
                # Choose the threshold just below the known feasible score.
                r=rng.uniform(.05,.7,n)
                f=rng.uniform(.6,1,(n,n))
                g=np.maximum(f,f.T)*(r[:,None]+r)
                np.fill_diagonal(g,0.)
                tau=np.mean(1/(1+r*r))-1e-7
                w=make_witness(g,EdgeSet(n,full_edges(n)))
                all_arr=full_witness_arrays(g)
                for d,adapts in [(1,(1,)),(2,()),(2,(1,2))]:
                    reject,_,_,_=ranked_reject(g,w,all_arr,grid,tau,d,adapts,10000,1024)
                    self.assertFalse(reject)

    def test_adaptive_ranked_equality_and_complete_conflicts(self):
        n=4
        g=np.full((n,n),8.)
        np.fill_diagonal(g,0.)
        w=make_witness(g,EdgeSet(n,full_edges(n)))
        for d,adapts in [(1,()),(1,(1,)),(2,(1,2))]:
            y,_,_,exhausted=ranked_reject(g,w,full_witness_arrays(g),np.arange(1,17)/8,
                                          .8,d,adapts,10000,1024)
            self.assertTrue(y)
            self.assertFalse(exhausted)


if __name__=='__main__':
    unittest.main()
