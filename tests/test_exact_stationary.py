"""Known source-feasible points and a two-cloud exact threshold for centered Taylor search."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np


class ExactStationaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir=tempfile.TemporaryDirectory()
        library=Path(cls.dir.name)/'exact.so'
        source=Path(__file__).resolve().parents[1]/'benchmarks/md_exact_stationary.cpp'
        subprocess.run(['g++','-std=c++17','-O2','-fPIC','-shared','-DMETRICTM_ROTATION_DEPTH=21',
                        '-DMETRICTM_STATIONARY_ROTATION=1',str(source),'-o',str(library)],check=True)
        cls.lib=ctypes.CDLL(str(library))
        p=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS');I=ctypes.c_int64
        cls.lib.md_exact_stationary.argtypes=[p,p,I,I,ctypes.c_int,p,I,I,I,p]
        cls.lib.md_exact_stationary.restype=ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def classify(self,x,y,cap=80):
        stats=np.zeros(4,np.int64)
        return self.lib.md_exact_stationary(np.ascontiguousarray(x,np.int64),np.ascontiguousarray(y,np.int64),
                1000,cap,10,np.ones(22,np.int64),0,4,5,stats)

    def test_threshold_equality(self):
        x=np.zeros((22,3),np.int64);y=x.copy();y[:11,0]=500;y[11:,0]=-500
        self.assertEqual(self.classify(x,y),0)

    def test_known_valid_rigid_motion(self):
        rng=np.random.default_rng(221680)
        for _ in range(12):
            x=rng.integers(-8000,8001,(22,3))
            y=x[:,[1,2,0]]+np.array([700,-312,57])+rng.integers(-200,201,(22,3))
            self.assertEqual(self.classify(x,y),0)

    def test_separated_two_clouds(self):
        x=np.zeros((22,3),np.int64);y=x.copy();y[:11,0]=3000;y[11:,0]=-3000
        self.assertEqual(self.classify(x,y,1000),1)


if __name__=='__main__':
    unittest.main()
