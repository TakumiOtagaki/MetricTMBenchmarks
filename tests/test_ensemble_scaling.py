"""Check streaming pair order and decisions against the in-memory implementation."""
import hashlib
import unittest

import numpy as np
from benchmarks.ensemble_scaling import measure
from benchmarks.test_split import SEED, run


class StreamedPairs(unittest.TestCase):
    def test_block_boundary(self):
        rng = np.random.default_rng(517)
        coords = rng.normal(size=(38,9,3))
        # Exercise both near-identical pairs and distinct random clouds.
        coords[::4] = coords[0] + rng.normal(scale=.01,size=coords[::4].shape)
        for method in ('exhaustive','fit_first','screen_first'):
            expected,calls = run(coords,.9,.8,SEED,method)
            digest = hashlib.sha256()
            for start in range(0,len(expected),512):
                digest.update(hashlib.sha256(expected[start:start+512].tobytes()).digest())
            _,_,_,_,_,refined,accept,reject,unresolved,signature = measure(
                coords,.9,.8,method,2)
            self.assertEqual(signature,digest.hexdigest())
            self.assertEqual(refined,calls)
            self.assertEqual([accept,reject,unresolved],[np.count_nonzero(expected==k) for k in (1,-1,0)])
