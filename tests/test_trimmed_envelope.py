import unittest
from itertools import combinations

import numpy as np
from scipy.integrate import quad

from benchmarks.trimmed_envelope import envelope_loss, local_bounds, trim_only, trimmed_curve
from benchmarks.trimmed_envelope_audit import WEIGHT_UNIT,certify_upper,enclose,horn_certificate,integer_energy,integer_group_loss
from benchmarks.trimmed_envelope_replay import verify_terms
from benchmarks.full_trimmed_curve import full_curve
from benchmarks.full_trimmed_audit import verify_one
from benchmarks.trimmed_whole import retained_minimum,split_curve
from benchmarks.trimmed_whole_audit import compact_sums,exact_split,omitted_proof
from benchmarks.trimmed_whole_replay import verify_whole
from benchmarks.trimmed_envelope import point_statistics
from metrictm import fit


class TrimmedEnvelopeTest(unittest.TestCase):
    def test_subset_curve_matches_direct_proper_kabsch(self):
        rng=np.random.default_rng(97)
        for n in (3,5,7):
            x,y=rng.normal(size=(2,n,3))
            proper,orth=trimmed_curve(x,y)
            for k in range(2,n+1):
                vals=[]
                for group in combinations(range(n),k):
                    ids=list(group)
                    vals.append(np.sum((fit(x[ids],y[ids])-y[ids])**2))
                self.assertAlmostEqual(proper[k],min(vals),places=8)
            self.assertTrue(np.all(proper+1e-10>=orth))
            for _ in range(12):
                shift=rng.normal(size=3)
                z=((x+shift-y)**2).sum(axis=1)
                self.assertGreaterEqual((z/(1+z)).sum()+1e-10,
                                        max(envelope_loss(proper),trim_only(proper)))

    def test_envelope_quadrature(self):
        energy=np.array([0.,0.,1.,1.3,4.8,5.,14.])
        m=len(energy)-1
        # Substitute t=z/(1-z), mapping the infinite integration interval to [0,1].
        def integrand(z):
            t=z/(1-z)
            return 2*(1-z)*min(energy+(m-np.arange(m+1))*t)
        val=quad(integrand,0,1,points=np.linspace(0,1,51),limit=500,epsabs=1e-9)[0]
        self.assertAlmostEqual(envelope_loss(energy),val,places=7)

    def test_mirrored_tetrahedron_excludes_high_score(self):
        x=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],dtype=float)
        proper,orth=trimmed_curve(x,-x)
        np.testing.assert_allclose(proper,[0,0,0,0,16],atol=2e-9)
        np.testing.assert_allclose(orth,0,atol=1e-10)
        self.assertAlmostEqual(1-envelope_loss(proper)/4,13/17,places=9)
        scores,n,_=local_bounds(x,-x,1.,4,2,967)
        self.assertEqual(n,1)
        self.assertAlmostEqual(scores[0],1.)
        self.assertLess(scores[2],.8)
        self.assertAlmostEqual(scores[3],1.)


    def test_split_and_omission_bounds_agree_with_full_enumeration(self):
        rng=np.random.default_rng(907)
        x,y=rng.normal(size=(2,8,3))
        proper,_=trimmed_curve(x,y)
        np.testing.assert_allclose(split_curve(x,y,51,2),proper,atol=1e-9)
        grouped,_,count,_=full_curve(x,y,51)
        np.testing.assert_allclose(grouped,proper,atol=1e-8)
        self.assertLessEqual(count,2**len(x))
        stat=point_statistics(x,y)
        for drop in range(6):
            self.assertAlmostEqual(retained_minimum(stat,drop),proper[8-drop],places=8)

    def test_rational_horn_replay_for_mirrored_tetrahedron(self):
        x=10000*np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
        optimum=16*10000**2
        self.assertTrue(horn_certificate(x,-x,optimum-1))
        self.assertEqual(omitted_proof(compact_sums(x,-x),0,optimum-1,False),optimum-1)
        with self.assertRaises(ArithmeticError):
            omitted_proof(compact_sums(x,-x),0,optimum,False)
        _,blocks=exact_split(x,-x,10000,17,2)
        lo,ld=verify_whole(x,-x,10000,[blocks,[optimum-1]])
        self.assertLess(5*lo,4*ld)
        a,b,_,saved=verify_one(x,-x,10000,[0,0,0,0,16],17)
        self.assertLess(5*a,4*b)
        self.assertGreaterEqual(a/b,13/17)
        self.assertEqual(verify_one(x,-x,10000,None,17,saved)[:2],(a,b))
        self.assertFalse(horn_certificate(x,-x,optimum))
        energy,den=integer_energy(x,-x,10000)
        self.assertTrue(all(v==0 for v in energy[:4]))
        self.assertGreater(energy[4]/den,15.9)
        num,d,terms=enclose(x,-x,10000,[(0,1,2,3)],np.array([1.]))
        self.assertGreaterEqual(num/d,13/17)
        self.assertLess(5*num,4*d)
        self.assertEqual(terms[0][1],WEIGHT_UNIT)
        n1,d1,cert=enclose(x,-x,10000,[(0,1,2,3)],np.array([1.]),True)
        g,w,v,h=cert[0]
        text=','.join(map(str,g))+f':{w}:{v}:'+','.join(map(str,h))
        self.assertEqual(verify_terms(x,-x,10000,text),(n1,d1))
        with self.assertRaises(ValueError):
            enclose(x,-x,10000,[(0,0,1,2)],np.array([1.]))
        n2,d2,_=certify_upper(x,-x,10000,maximum=4)
        self.assertLess(5*n2,4*d2)
        self.assertGreaterEqual(n2/d2,13/17)

if __name__=='__main__':
    unittest.main()
