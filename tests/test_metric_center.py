import unittest

from benchmarks.consensus_groups import center_pair_bounds


class MetricCenter(unittest.TestCase):
    def test_only_two_distinct_direct_spokes_certify_a_pair(self):
        scores = {(0, 1): .95, (0, 2): .95, (0, 3): .9499999999}
        self.assertEqual(center_pair_bounds(scores, .8), {(1, 2): (.8, 0)})

    def test_strongest_center_and_ties(self):
        scores = {(0, 2): .96, (0, 3): .97, (1, 2): .97, (1, 3): .98}
        self.assertAlmostEqual(center_pair_bounds(scores, .8)[2, 3][0], 1-(.03**.5+.02**.5)**2)
        self.assertEqual(center_pair_bounds(scores, .8)[2, 3][1], 1)
        scores[0, 2], scores[0, 3] = .97, .98
        self.assertEqual(center_pair_bounds(scores, .8)[2, 3], center_pair_bounds({k:v for k,v in scores.items() if k[0]==0}, .8)[2, 3])

    def test_asymmetric_inclusive_boundary(self):
        # sqrt(.008)+sqrt(.128) = sqrt(.2) exactly.
        for b, passes in [(.872, True), (.8719999999999999, False), (.90, True)]:
            got = center_pair_bounds({(0,1): .992, (0,2): b}, .8)
            self.assertEqual((1,2) in got, passes)
            if b == .872:
                self.assertEqual(got[1,2], (.8,0))
