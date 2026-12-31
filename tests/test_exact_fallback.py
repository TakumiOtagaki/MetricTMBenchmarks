import importlib.util
import unittest
from unittest.mock import patch

from benchmarks.exact_fallback import decide, resolve_open


class FallbackTests(unittest.TestCase):
    def test_only_open_pairs_are_sent_to_solver(self):
        states = [1, -1, 0, 0]
        sources = ['pose', 'spacing', 'open', 'open']
        with patch('benchmarks.exact_fallback.decide',side_effect=[0,1]) as solve:
            resolve_open(['x','y','z'],[0,1,0,0],[1,2,2,1],states,sources,timeout_ms=3)
        self.assertEqual(solve.call_count,2)
        self.assertEqual(states,[1,-1,0,1])
        self.assertEqual(sources,['pose','spacing','unknown','real_arithmetic'])

    @unittest.skipUnless(importlib.util.find_spec('z3'),'install z3-solver for real arithmetic')
    def test_exact_cutoff_and_nearby_rational(self):
        # A unit separation discrepancy at d=1 has optimum 4/5.
        x = [[0,0,0],[2,0,0]]
        y = [[0,0,0],[1,0,0]]
        self.assertEqual(decide(x,y,'0.8',1,10000),1)
        self.assertEqual(decide(x,y,'0.800000000000000001',1,10000),-1)

    @unittest.skipUnless(importlib.util.find_spec('z3'),'install z3-solver for real arithmetic')
    def test_translation(self):
        self.assertEqual(decide([[0,0,0]],[[1,2,3]],tau=1,timeout_ms=5000),1)
