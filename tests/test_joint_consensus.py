import unittest
import numpy as np
from numpy.testing import assert_allclose
from benchmarks.joint_consensus import JointScores,fit_group,verify_group


class JointConsensusTests(unittest.TestCase):
    def test_gradient_includes_shared_rotation_and_translation(self):
        rng=np.random.default_rng(383)
        x=rng.normal(size=(4,11,3))
        model=JointScores(x,.7)
        a=rng.normal(size=18)
        analytic=model.evaluate(a)[1].copy()
        for k in range(len(a)):
            delta=np.zeros_like(a);delta[k]=1e-6
            fd=(model.evaluate(a+delta)[0]-model.evaluate(a-delta)[0])/(2e-6)
            assert_allclose(fd,analytic[:,k],atol=3e-9)

    def test_four_rigid_copies_share_one_pose(self):
        from scipy.spatial.transform import Rotation
        rng=np.random.default_rng(12)
        x=rng.normal(size=(10,3));g=x@Rotation.random(4,random_state=rng).as_matrix()+rng.normal(size=(4,1,3))
        _,r,t=fit_group(g,1.)
        low,_,_=verify_group(np.rint(10000*g).astype(np.int64),r,t,10000)
        self.assertTrue(all(v/d>.999 for _,_,v,d in low))
