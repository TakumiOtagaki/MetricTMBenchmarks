from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmarks.weight_general import load_weight


class WeightCoverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('g++'):
            raise unittest.SkipTest('C++17 compiler unavailable')
        cls.folder=TemporaryDirectory()
        lib=Path(cls.folder.name)/'weight.so'
        src=Path(__file__).resolve().parents[1]/'benchmarks/weight_general.cpp'
        subprocess.run(['g++','-std=c++17','-O2','-fPIC','-shared',str(src),'-o',str(lib)],check=True)
        cls.fn=load_weight(lib)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def check(self,x,y,d,rounding=0,limit=3000):
        x=np.ascontiguousarray(x,dtype=np.int64)
        y=np.ascontiguousarray(y,dtype=np.int64)
        counts=np.zeros(6,np.int64)
        return self.fn(x,y,len(x),d,rounding,limit,counts),counts

    def test_attained_boundary_and_separated_source(self):
        x=np.zeros((8,3),int)
        y=x.copy()
        y[:4,0]=5
        y[4:,0]=-5
        # The identity gives every site score 1/(1+(5/10)^2)=4/5.
        self.assertEqual(self.check(x,y,10)[0],0)
        y[:,0]*=2
        self.assertEqual(self.check(x,y,10)[0],1)

    def test_coordinate_uncertainties_can_share_an_exact_pose(self):
        rng=np.random.default_rng(1874)
        p=rng.integers(-15,16,size=(8,3))
        a=rng.integers(0,2,size=(8,3))
        # p+1/2 is a common source realization of both lattice arrays.
        result,_=self.check(p+a,p+1-a,1,rounding=1)
        self.assertEqual(result,0)

    def test_any_known_qualifying_pose_survives(self):
        rng=np.random.default_rng(205)
        for n in [3,8,19,24]:
            x=rng.integers(-80,81,size=(n,3))
            y=x+np.array([301,-171,18])+rng.integers(-2,3,size=(n,3))
            self.assertEqual(self.check(x,y,8,limit=200)[0],0)


if __name__=='__main__':
    unittest.main()
