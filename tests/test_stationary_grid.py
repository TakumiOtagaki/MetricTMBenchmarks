from fractions import Fraction
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.md_common_quartet import matrix
from benchmarks.stationary_cover import rotate_grid,source_lattice


class StationaryGridTests(unittest.TestCase):
    def test_change_of_axes_encloses_source_after_centering(self):
        tokens=np.array([['0.015','-15.25','1.499995'],['-12.5','0.005','-2'],
                         ['1.01020304','3.14159265358979','-0.123456']])
        centered,den=source_lattice(tokens)
        pose=Rotation.from_quat([.3,-.4,.2,.7]).as_matrix()
        rounded=rotate_grid(centered,den,pose,100000)
        q=np.rint(Rotation.from_matrix(pose).as_quat()*10**9)
        det,mat=matrix(q)
        literal=np.array([[Fraction(s) for s in row] for row in tokens],dtype=object)
        expected=((literal-literal.mean(axis=0))@mat)*100000/det
        self.assertTrue(all(abs(u-v)<=Fraction(1,2) for u,v in zip(rounded.flat,expected.flat)))

    def test_half_ticks_around_zero(self):
        tokens=np.array([['-0.000005','0','0'],['0.000005','0','0']])
        x,den=source_lattice(tokens)
        grid=rotate_grid(x,den,np.eye(3),100000)
        self.assertEqual(list(grid[:,0]),[0,1])


if __name__=='__main__':
    unittest.main()
