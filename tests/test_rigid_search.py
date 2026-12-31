import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.rigid_pilot import load_search


class RigidCoverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch=tempfile.TemporaryDirectory()
        out=Path(cls.scratch.name)/'rigid.so'
        source=Path(__file__).resolve().parents[1]/'benchmarks/rigid_search/certify.cpp'
        subprocess.run(['c++','-O2','-std=c++17','-shared','-fPIC',str(source),'-o',str(out)],check=True)
        cls.fn=load_search(out)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def decide(self,x,y,d=5000,nodes=1000):
        p,q=[np.ascontiguousarray(np.rint(a*10000),dtype=np.int64) for a in (x,y)]
        return self.fn(p,q,len(p),d,nodes,6,np.zeros(4,dtype=np.int64))

    def test_true_pose_at_random_rotations_and_translations(self):
        rng=np.random.default_rng(347)
        for _ in range(15):
            x=rng.normal(size=(12,3))*8
            y=x@Rotation.random(random_state=rng).as_matrix()+rng.uniform(-30,30,3)
            y[-2:]+=40  # remaining 10 of 12 alone suffice at .8
            self.assertEqual(self.decide(x,y),0)

    def test_threshold_tie_and_degenerate_cases(self):
        z=np.zeros((8,3))
        self.assertEqual(self.decide(z,z),0)
        line=np.zeros((2,3))
        line[:,0]=[-1.,1.]
        other=line.copy()
        other[:,0]+=[-.25,.25]
        self.assertEqual(self.decide(line,other),0)

    def test_negative_with_same_intramolecular_distances(self):
        # Four labeled, well-separated tetrahedral vertices and their mirror.
        # Any three noncollinear sites fit exactly, four cannot.
        x=5*np.array([[1,1,1],[-1,-1,1],[-1,1,-1],[1,-1,-1]],dtype=float)
        mirror=x.copy()
        mirror[:,0]*=-1
        self.assertEqual(self.decide(x,mirror,3000,100000),1)
        self.assertEqual(self.decide(x,mirror,3000,1),0)
