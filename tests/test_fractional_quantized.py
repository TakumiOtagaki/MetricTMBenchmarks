import unittest
from decimal import Decimal
from math import isqrt

import numpy as np

from benchmarks.fractional_boundary_replay import exact_bound
from benchmarks.fractional_certified import classify,features,fixed_reject,table,maximum_edge_error
from benchmarks.fractional_quantized import GRID,UNIT,bound,floor_root,greedy_sums,pair_lengths,scale_upper
from benchmarks.fractional_cascade import graph_arrays
from scipy.spatial.distance import pdist


class FractionalQuantizedTests(unittest.TestCase):
    def test_extreme_integer_lengths_and_rounding_direction(self):
        rng=np.random.default_rng(815)
        for n in [0,1,2,3,4,9,10**14-1,10**14,10**14+1,3*10**14]+list(rng.integers(0,3*10**14,50)):
            self.assertEqual(floor_root(int(n)),isqrt(int(n)))
        for d in (3000,50000,200000):
            for g in (0,1,d,2*d,17000000):
                u=Decimal(g)/d
                ideal=2*u*u/(4+u*u) if 3*g*g<=4*d*d else (3-(1+4/(u*u)).sqrt())/2
                self.assertLessEqual(Decimal(bound(g,d))/UNIT,ideal)

    def test_forward_certificate_against_explicit_coordinate_decimal(self):
        a=np.asarray([[0,0,0],[1,0,0],[2,2,0],[1,4,2]],dtype=float)
        x=np.stack((a,20*a))
        grid=pair_lengths(np.rint(x*GRID).astype(np.int64))
        h=np.stack([pdist(v) for v in x])
        off,v,flat=graph_arrays(4,2,113)[2]
        got=greedy_sums(h,grid,np.array([0]),np.array([1]),off,v,flat,3000)[0]
        # A conservative prefix reaching threshold suffices to reject.
        self.assertGreater(5*got,2*len(a)*UNIT)
        exact=[[list(map(Decimal,map(str,p))) for p in row] for row in x]
        num,den=exact_bound(exact,{(0,3):2,(1,2):2},False)
        self.assertLess(5*num,4*den)

    def test_lookup_uses_conservative_bin_endpoint(self):
        vals=table(100000,3000,8)
        for gap in [0,3,5,7,3470,16667,100000]:
            lower=Decimal(int(vals[gap//8]))/UNIT
            small=Decimal(max(0,gap-5))/3000
            ideal=2*small*small/(4+small*small) if 3*small*small<=4 else (3-(1+4/(small*small)).sqrt())/2
            self.assertLessEqual(lower,ideal)
        # Strict inequality: when total shortfall equals 1/5 of L no rejection.
        f=np.array([[0],[1]],dtype=np.int32)
        self.assertFalse(fixed_reject(f,np.array([0]),np.array([1]),np.array([[0]]),
                                     np.array([0,2*UNIT//5],dtype=np.int32),1,2)[0])

    def test_certified_negative_and_positive_on_original_coordinates(self):
        rng=np.random.default_rng(187)
        base=rng.normal(size=(10,3))*5
        x=np.stack([base,base+np.array([31.,27.,-5.]),20*base])
        q=np.rint(x*GRID).astype(np.int64)
        for policy in ['fixed','greedy','cascade']:
            states,_=classify(x,q,183,False,policy,8)
            np.testing.assert_array_equal(states,[1,-1,-1])

    def test_error_band_covers_worst_gap_and_scale_in_each_bin(self):
        from metrictm import two_point_penalty
        for lo,hi in [(3000,3000),(40500,40501)]:
            step=8
            max_floor=210000
            cost=table(max_floor,hi,step)
            gaps=np.arange(0,max_floor+1,13,dtype=np.int64)
            upper=two_point_penalty((gaps+5)/lo)
            lower=cost[gaps//step].astype(float)/UNIT
            eta=float(maximum_edge_error(step,max_floor,lo,hi))
            self.assertTrue(np.all(upper>=lower))
            self.assertLessEqual(float(np.max(upper-lower)),eta)

    def test_protein_and_rna_grid_scale_round_high(self):
        self.assertEqual(scale_upper(22,False,GRID),6000)
        hi=scale_upper(120,True,GRID)
        self.assertGreaterEqual((100*hi+180*GRID)**3,(124*GRID)**3*105)
