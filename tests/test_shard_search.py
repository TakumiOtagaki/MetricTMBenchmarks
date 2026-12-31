import unittest

import numpy as np

try:
    from benchmarks.shard_search import ShardIndex, penalty
except ModuleNotFoundError as exc:
    if exc.name != 'numba':
        raise
    ShardIndex=None

from metrictm import matching_features, matching_upper, score, two_point_penalty


@unittest.skipIf(ShardIndex is None, 'compiled experiment requires numba')
class ShardTests(unittest.TestCase):
    def test_stream(self):
        rng=np.random.default_rng(98)
        n,L=91,9
        poses=rng.normal(size=(n,L,3))
        poses[10:40]=poses[0]
        poses[40:50]*=30
        edges=np.stack([rng.permutation(L)[:8].reshape(-1,2) for _ in range(5)])
        f=np.stack([matching_features(x,edges) for x in poses])
        for tau in (.0,.55,.8,1.):
            for mode in ShardIndex.MODES:
                index=ShardIndex(f,poses,1,tau,mode,capacity=2,buffer=8)
                for i in range(n):
                    stats,_,labels=index.query(poses[i],f[i],True)
                    self.assertEqual(sum(stats[[2,4,5,6]]),i)
                    if mode=='scan':
                        expected=np.array([1 if score(x,poses[i],1)>=tau else
                                           0 if matching_upper(y,f[i],L,1)<tau else 2
                                           for x,y in zip(poses[:i],f[:i])])
                        if i==0: oracle=[]
                        np.testing.assert_array_equal(labels,expected)
                        oracle.append(labels)
                    else:
                        np.testing.assert_array_equal(labels,oracle[i])
                    index.insert(i)
    def test_penalty(self):
        x=np.r_[0,2/np.sqrt(3),np.geomspace(.001,1e4,100)]
        np.testing.assert_allclose([penalty(a) for a in x],two_point_penalty(x),
                                   rtol=2e-15,atol=2e-15)
