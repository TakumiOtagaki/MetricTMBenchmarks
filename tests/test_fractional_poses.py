import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.fractional_certified import classify
from benchmarks.fractional_inline import PoseChecks
from benchmarks.fractional_pose_recheck import pose
from benchmarks.fractional_positive_audit import GRID,UNIT,FINE,placed,lower_num,fine_witness,quantize


class CoordinatePoseTests(unittest.TestCase):
    def test_inline_hits_and_negative_certificates(self):
        base=np.random.default_rng(41).normal(size=(40,3))*3
        x=np.stack([base,base@Rotation.from_rotvec([1.,-.3,1.]).as_matrix()+.05,20*base])
        coarse=np.rint(x*GRID).astype(np.int64)
        fine=np.rint(x*FINE).astype(np.int64)
        state,_=classify(x,coarse,12,False,'cascade',8,PoseChecks(fine))
        np.testing.assert_array_equal(state,[1,-1,-1])

    def test_integer_pose_application_represents_proper_rotation(self):
        rng=np.random.default_rng(17)
        for _ in range(10):
            x=rng.uniform(-40,40,(40,3))
            y=rng.uniform(-40,40,(40,3))
            rot=Rotation.random(random_state=rng).as_matrix()
            trans=rng.uniform(-9,9,3)
            q,t=quantize(rot,trans,GRID,32768)
            exact=Rotation.from_quat(q.astype(float)).as_matrix()
            gx=np.rint(x*GRID).astype(np.int64)
            gy=np.rint(y*GRID).astype(np.int64)
            z=placed(gx,q,t)
            ref=gx@exact+t
            np.testing.assert_allclose(z,ref,atol=.50001,rtol=0)
            alt=pose(np.rint(x*FINE).astype(np.int64),q,t,GRID)
            np.testing.assert_allclose(alt/FINE,z/GRID,atol=.0002,rtol=0)
            r=np.linalg.norm(x@exact+t/GRID-y,axis=1)
            true=np.mean(1/(1+(r/.6)**2))
            self.assertLessEqual(lower_num(z,gy,6000)/(len(x)*UNIT),true)
            n,d,fq,ft=fine_witness(np.rint(x*FINE).astype(np.int64),np.rint(y*FINE).astype(np.int64),
                                   rot,trans,600000)
            rr=np.linalg.norm(x@Rotation.from_quat(fq).as_matrix()+ft/FINE-y,axis=1)
            self.assertLessEqual(n/d,np.mean(1/(1+(rr/.6)**2)))
