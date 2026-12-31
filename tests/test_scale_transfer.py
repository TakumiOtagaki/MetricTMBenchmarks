from fractions import Fraction as F
import unittest

from benchmarks.scale_transfer import extreme_mean, interval, moved_site


class ScaleTransferTests(unittest.TestCase):
    def test_extremal_scores_at_fixed_mean(self):
        for k in (F(1,2),F(1),F(2)):
            for vector in ((F(1,8),F(1,4),F(3,4),F(1)),
                           (F(0),F(0),F(1),F(1)),(F(1),)*4,(F(0),)*4):
                s=sum(vector)/4
                lo,hi=interval(s,s,k,k,4)
                actual=sum(moved_site(q,k) for q in vector)/4
                self.assertLessEqual(lo,actual)
                self.assertLessEqual(actual,hi)
                self.assertEqual({lo,hi},{extreme_mean(s,k,4),moved_site(s,k)})

    def test_attained_endpoints_and_inexact_scale(self):
        for k in (F(1,3),F(3)):
            s=F(5,8)
            concentrated=(F(1),F(1),F(1,2),F(0))
            self.assertEqual(sum(moved_site(q,k) for q in concentrated)/4,extreme_mean(s,k,4))
            lo,hi=interval(F(1,2),F(3,4),k-F(1,1000),k+F(1,1000),4)
            for value in (extreme_mean(s,k,4),moved_site(s,k)):
                self.assertLessEqual(lo,value)
                self.assertLessEqual(value,hi)


if __name__=='__main__':
    unittest.main()
