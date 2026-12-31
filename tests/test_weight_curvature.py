import unittest
from itertools import combinations
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import shutil

import numpy as np

from benchmarks.anchor_envelope import conditional_ranges,single_anchor_curves
from benchmarks.anchor_source import recover_bounds,verify_curves
from benchmarks.curvature_benchmark import load_kernel,measure
from benchmarks.curvature_catalogue import call
from benchmarks.trimmed_whole_audit import compact_sums
from benchmarks.weight_curvature import Q,source_radius_box
from benchmarks.weight_stationary import StationaryBox
from metrictm import fit


class CurvatureTest(unittest.TestCase):
    def test_anchored_subsets_against_brute_force_and_pose(self):
        rng=np.random.default_rng(379)
        n,d=7,100
        x=rng.integers(-500,500,(n,3))
        t=np.array([35,-20,11])
        y=x+t+rng.integers(-15,16,(n,3))
        y[-1]+=np.array([170,-135,80])
        q=1/(1+((x+t-y)**2).sum(axis=1)/d**2)
        self.assertGreater(q.mean(),.8)
        inc,exc,_=single_anchor_curves(x/d,y/d,17)
        for k in range(1,n+1):
            values=[]
            for group in combinations(range(n),k):
                ids=list(group)
                sse=((fit(x[ids].astype(float),y[ids].astype(float))-y[ids])**2).sum()/d**2
                values.append((set(group),sse))
            for a in range(n):
                given=min(v for g,v in values if a in g)
                self.assertAlmostEqual(inc[a,k-1],given,places=8)
                if k<n:
                    omitted=min(v for g,v in values if a not in g)
                    self.assertAlmostEqual(exc[a,k],omitted,places=8)
        low,high,_=conditional_ranges(inc,exc,64)
        il,el,_,saved=verify_curves(x,y,inc,exc,d,761)
        lo,hi=recover_bounds(il,el,d,64,low,high)
        self.assertTrue(np.all(np.asarray(lo)<=64*q))
        self.assertTrue(np.all(np.asarray(hi)>=64*q))
        il2,el2,_,_=verify_curves(x,y,*saved,d,761,True)
        self.assertEqual((il,el),(il2,el2))

    def test_weighted_curvature_contains_a_qualifying_pose(self):
        rng=np.random.default_rng(1001)
        for n in (8,19,24):
            for _ in range(3):
                x=rng.integers(-400,401,size=(n,3))
                t=np.array([350,-240,113])
                y=x+t+rng.integers(-8,9,size=(n,3))
                d=25
                true=1/(1+((x+t-y)**2).sum(axis=1)/d**2)
                self.assertGreater(true.mean(),.8)
                lo=np.maximum(0,(Q*true).astype(int)-rng.integers(0,800,size=n)).tolist()
                hi=np.minimum(Q,np.ceil(Q*true).astype(int)+rng.integers(0,800,size=n)).tolist()
                stats=compact_sums(x,y).astype(object)
                neg,L,H=source_radius_box(x.astype(object),y.astype(object),stats,d,0,lo,hi,
                                          [5*l*h for l,h in zip(lo,hi)],Q)
                self.assertFalse(neg)
                self.assertTrue(np.all(np.asarray(L)<=Q*true+1e-8))
                self.assertTrue(np.all(np.asarray(H)>=Q*true-1e-8))

    def test_stationary_contraction_contains_weighted_optimum(self):
        rng=np.random.default_rng(203)
        for _ in range(8):
            x=rng.integers(-120,121,size=(15,3))
            y=x+np.array([19,-35,11])+rng.integers(-4,5,size=x.shape)
            d=18
            q_weight=rng.uniform(.83,.99,len(x))
            transformed=fit(x.astype(float),y.astype(float),q_weight**2)
            q_pose=1/(1+np.sum((transformed-y)**2,axis=1)/d**2)
            lo=np.maximum(0,np.floor(Q*np.minimum(q_weight,q_pose)).astype(int)-3).tolist()
            hi=np.minimum(Q,np.ceil(Q*np.maximum(q_weight,q_pose)).astype(int)+3).tolist()
            neg,L,H=StationaryBox(x,y,d,0).contract(lo,hi)
            self.assertFalse(neg)
            self.assertTrue(np.all(np.asarray(L)<=Q*q_pose+1e-8))
            self.assertTrue(np.all(np.asarray(H)>=Q*q_pose-1e-8))

    @unittest.skipUnless(shutil.which('g++'),'C++ compiler unavailable')
    def test_native_labels_and_rational_pose(self):
        with TemporaryDirectory() as tmp:
            lib=Path(tmp)/'cover.so'
            src=Path(__file__).resolve().parents[1]/'benchmarks/weight_curvature_native.cpp'
            subprocess.run(['g++','-std=c++17','-O2','-DMETRICTM_MAX_SITES=192','-shared','-fPIC',str(src),'-o',str(lib)],check=True)
            fn=load_kernel(lib)
            cutoff_fn=load_kernel(lib,True)
            rng=np.random.default_rng(87)
            n=8
            x=rng.integers(-50,51,size=(n,3))
            y=x+np.array([5,-13,20])
            args=[10,0,300,[0]*n,[1]*n,1,1]
            result,*_,proof=measure(fn,x,y,*args)
            self.assertEqual(result,2)
            self.assertEqual(proof,1)
            x=np.zeros((8,3),int);y=x.copy();y[:4,0]=10;y[4:,0]=-10
            st=measure(fn,x,y,10,0,3000,[0]*n,[1]*n,1,1)[0]
            self.assertEqual(st,1)
            y[:4,0]=5;y[4:,0]=-5
            st=measure(fn,x,y,10,0,2000,[0]*n,[1]*n,1,1)[0]
            self.assertNotEqual(st,1)
            for n in (22,73,188):
                x=rng.integers(-10000,10001,size=(n,3))
                # An exactly representable quarter turn and a translation.
                y=x[:,[1,0,2]].copy()
                y[:,0]*=-1
                y+=np.array([57,-31,84])
                y+=rng.integers(-2,3,size=y.shape)
                witness={}
                ans,_,_,_=call(fn,x,y,102,100,128,witness=witness)
                self.assertEqual(ans,'A')
                self.assertTrue(witness['weights'])
                fixed=call(fn,x,y,102,100,128)
                equivalent=call(cutoff_fn,x,y,102,100,128,cutoff=Fraction(4,5))
                self.assertEqual(fixed[:2],equivalent[:2])
                self.assertEqual(call(cutoff_fn,x,y,102,100,128,cutoff=Fraction(97,100))[0],'A')
            for _ in range(10):
                n=9
                x=rng.integers(-300,301,size=(n,3))
                shift=np.array([133,-71,42])
                y=x+shift+rng.integers(-6,7,size=x.shape)
                d=10
                guaranteed=sum(Fraction(d*d,d*d+int(r@r)) for r in x+shift-y)/n
                tau=Fraction(int(1000*guaranteed),1000)
                for mode in (2,3):
                    got=call(cutoff_fn,x,y,d,d,80,rounding=0,cutoff=tau,adaptive=mode)[0]
                    self.assertNotEqual(got,'R')
            x=np.zeros((4,3),np.int64)
            y=np.array([[5,0,0],[5,0,0],[-5,0,0],[-5,0,0]],np.int64)
            # At separation d the two-site optimum is the midpoint, with score 4/5.
            self.assertNotEqual(call(cutoff_fn,x,y,10,10,1024,rounding=0,cutoff=Fraction(4,5))[0],'R')
            for mode in (1,2,3):
                self.assertEqual(call(cutoff_fn,x,y,10,10,10000,rounding=0,cutoff=Fraction(81,100),adaptive=mode)[0],'R')




if __name__=='__main__':
    unittest.main()
