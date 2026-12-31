import unittest
from decimal import Decimal, localcontext
from random import Random

from benchmarks.fractional_audit import GRID, UNIT, edge_lower, lengths, replay, scale_upper, rounded_coordinate
from benchmarks.fractional_external_audit import protein_scale_upper


class FractionalAuditTests(unittest.TestCase):
    def test_conservative_kernel_over_both_pieces(self):
        rng = Random(639)
        with localcontext() as ctx:
            ctx.prec = 60
            for d in [300000,593821,4000000]:
                gs = [0,1,int(2*d/(3**.5))-1,int(2*d/(3**.5))+1,10**18]
                for g in gs+[rng.randrange(30*d) for _ in range(100)]:
                    s = Decimal(g)/d
                    expected = (2*s*s/(4+s*s) if 3*g*g<=4*d*d
                                else (3-(1+4/(s*s)).sqrt())/2)
                    lower = Decimal(edge_lower(g,d))/UNIT
                    self.assertLessEqual(lower,expected)
                    self.assertLess(expected-lower,Decimal('0.000002'))

    def test_exact_decimal_rounding_and_ties(self):
        for value,expected in [('0.0000005',0),('-0.0000005',0),('0.0000015',2),('-0.0000015',-2),
                               ('0.00000050000000000000000000000000000000000001',1)]:
            self.assertEqual(rounded_coordinate(value,10**6),expected)

    def test_scale_direction(self):
        for n in range(30,190):
            exact = Decimal('.6')*(Decimal(n)-Decimal('.5')).sqrt()-Decimal('2.5')
            self.assertLessEqual(exact,Decimal(scale_upper(n))/GRID)
            hi = protein_scale_upper(n)
            rad = (124*GRID)**3*(n-15)
            self.assertGreaterEqual((100*hi+180*GRID)**3,rad)
            if hi>GRID//2:
                self.assertLess((100*(hi-1)+180*GRID)**3,rad)

    def test_replay_refuses_degrees_above_one(self):
        x=lengths([['0','0','0'],['1','0','0'],['1','1','0']])
        with self.assertRaises(ValueError):
            replay('0-1-2 1-2-1',x,x,3,GRID)
        for terms in ['0-1-1 0-1-1','1-1-2','1-2-3','0-3-1']:
            with self.assertRaises(ValueError):
                replay(terms,x,x,3,GRID)
        n,d=replay('0-1-1 1-2-1 0-2-1',x,x,3,GRID)
        self.assertEqual(n,d)
