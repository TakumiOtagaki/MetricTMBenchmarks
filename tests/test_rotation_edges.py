"""Known poses at the inclusive cutoff and chirality on the 22-site rotation kernel."""
import ctypes
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np


class RotationCellTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc=shutil.which('g++')
        if not cc:raise unittest.SkipTest('g++ required for the rotation kernel')
        cls.temp=tempfile.TemporaryDirectory()
        lib=Path(cls.temp.name)/'rotation.so'
        root=Path(__file__).resolve().parents[1]
        subprocess.run([cc,'-std=c++17','-O2','-shared','-fPIC',str(root/'benchmarks/md_rotation_edges.cpp'),
                        '-o',str(lib)],check=True)
        cls.lib=ctypes.CDLL(str(lib))
        ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        pi=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        cls.lib.md_rotation_edges.argtypes=[ptr,ptr,pi,ctypes.c_int,ctypes.c_int,ctypes.c_int,ptr]

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def kernel(self,x,y,pi,depth):
        self.assertEqual(self.lib.md_rotation_length(),22)
        self.assertEqual(self.lib.md_rotation_scale(),6000)
        stats=np.zeros(5,dtype=np.int64)
        return self.lib.md_rotation_edges(np.ascontiguousarray(x,dtype=np.int64),np.ascontiguousarray(y,dtype=np.int64),
                                          np.ascontiguousarray(pi,dtype=np.int32),50000,15,depth,stats)

    def test_inclusive_threshold(self):
        # The rational unit quaternion (1,2,3,4)/sqrt(30) gives an exact
        # geometric fit with each residual exactly d/2 after the known rotation.
        rng=np.random.default_rng(20261206)
        x=30*rng.integers(-12000,12001,(22,3))
        r=np.array([[4,-20,22],[28,10,4],[-10,20,20]],dtype=np.int64)
        np.testing.assert_array_equal(r@r.T,900*np.eye(3))
        y=x@r//30+np.array([100000,-90000,210000])
        y[:,0]+=np.where(np.arange(22)%2,3000,-3000)
        for boxes in (-1,0,1,11):
            self.assertEqual(self.kernel(x,y,rng.permutation(22),boxes),0)

    def test_all_lengths_match_but_chirality_changes(self):
        tetra=40000*np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
        x=np.repeat(tetra,[6,6,5,5],axis=0)
        y=x.copy();y[:,0]*=-1
        np.testing.assert_array_equal(np.square(x[:,None]-x).sum(2),np.square(y[:,None]-y).sum(2))
        self.assertEqual(self.kernel(x,y,np.roll(np.arange(22),5),1),1)

    def test_invalid_assignment(self):
        x=np.zeros((22,3),dtype=np.int64)
        self.assertEqual(self.kernel(x,x,np.zeros(22,dtype=int),1),-1)
