import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class RigidCutoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        lib = Path(cls.scratch.name) / 'rigid.so'
        source = Path(__file__).resolve().parents[1] / 'benchmarks/rigid_search/certify.cpp'
        subprocess.run(['c++', '-O2', '-std=c++17', '-shared', '-fPIC', str(source), '-o', str(lib)], check=True)
        cls.decide = ctypes.CDLL(str(lib)).rigid_reject_at
        points = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
        cls.decide.argtypes = [points, points, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                               ctypes.c_int, points, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
        cls.decide.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def call(self, x, y, p, q, mode, d=200, nodes=1000):
        args = [np.ascontiguousarray(a, dtype=np.int64) for a in (x, y)]
        return self.decide(*args, len(x), d, nodes, 12, np.zeros(4, dtype=np.int64), p, q, mode)

    def test_certified_negative_requires_all_four_charts(self):
        x = 2000*np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]])
        for mode in range(5):
            self.assertEqual(self.call(x, -x, 19, 20, mode, nodes=10000), 1)
            self.assertEqual(self.call(x, -x, 19, 20, mode, nodes=1), 0)

    def test_pose_at_threshold_for_several_rational_residuals(self):
        # A feasible pose on the unrounded coordinates gives both sites residual b.
        for a,b in ((100,100), (300,100), (200,100), (110,200)):
            x = np.array([[-1000,0,0], [1000,0,0]])
            y = x + np.array([[-b,0,0], [b,0,0]])
            for mode in range(5):
                self.assertEqual(self.call(x,y,a*a,a*a+b*b,mode,d=a), 0)

    def test_grid_rounding_and_fractional_translations(self):
        rng = np.random.default_rng(9381)
        for k in range(8):
            x = rng.normal(size=(12,3))*19000
            y = x @ Rotation.random(random_state=rng).as_matrix() + [.4999, -.5001, 13.333]
            if k%3:
                y[-(k%3):] += 2700
            # Derive the cutoff from the known actual pose, before input rounding.
            # A fixed subset was translated together; these residuals are explicit.
            shifted = (k%3) if k%3 else 0
            achieved = (12-shifted + shifted/(1+3*(2700/200)**2))/12
            for mode in (1,2,3,4):
                self.assertEqual(self.call(np.rint(x),np.rint(y),int(999*achieved),1000,mode), 0)

    def test_abi_rejects_unsupported_arguments(self):
        x=np.zeros((3,3),dtype=np.int64)
        self.assertEqual(self.call(x,x,1,11,1),-1)
        self.assertEqual(self.call(x,x,8,10,5),-1)
        x[0,0]=10_000_001
        self.assertEqual(self.call(x,x,4,5,0),-1)
