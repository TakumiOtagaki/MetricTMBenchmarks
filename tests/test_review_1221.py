"""Cross-check the manuscript's reported aggregates against the archived rows."""
import csv
from fractions import Fraction
from math import comb
from pathlib import Path
import unittest

DATA = Path(__file__).resolve().parents[1] / 'results' / 'review-1221'


def rows(name):
    with (DATA / (name + '.csv')).open() as stream:
        return list(csv.DictReader(stream))


class RevisionChecks(unittest.TestCase):
    def test_update_counts(self):
        runs = rows('updates')
        self.assertEqual(len({r['target'] for r in runs}), 42)
        keys = ('k0', 'k1', 'k2', 'k5', 'k10')
        for r in runs:
            self.assertEqual([int(r[k]) for k in ('files','complete','distinct','pairs')],
                             [153,153,152,comb(152,2)])
            counts = [int(r[k]) for k in keys]
            self.assertEqual(counts, sorted(counts))
            self.assertGreater(counts[-1], counts[0])
        self.assertEqual([sum(int(r[k]) for r in runs) for k in keys],
                         [25218,26653,26962,27051,27052])

    def test_exclusions(self):
        data = rows('exclusions')
        for pct, n in zip(range(60,81,5), [23989,48940,53367,54788,55802]):
            pool = [r for r in data if int(r['tau_percent']) == pct]
            self.assertEqual(len({r['target'] for r in pool}), 5)
            self.assertEqual(sum(int(r['pairs']) for r in pool), 57380)
            self.assertEqual(sum(int(r['excluded']) for r in pool), n)

    def test_pivot(self):
        comparisons = rows('pivot')
        self.assertEqual(len({r['model'] for r in comparisons}), 47)
        self.assertTrue(all(r['pivot']=='4tua_RA' and r['sites']=='2774' for r in comparisons))
        values = [float(r['reported_score']) for r in comparisons]
        self.assertEqual((min(values),max(values)), (.99346,.99988))

    def test_protein(self):
        r, = rows('T1284_full_closest.summary')
        n = int(r['tm_fixed_survivors'])
        self.assertEqual(int(r['distinct_geometry_pairs']), comb(8040,2))
        self.assertEqual(n - int(r['tm_dense_exclusions']) - int(r['tm_sse_exclusions']), 1)
        p, = [r for r in rows('T1284_full_closest.pairs') if r['metric']=='TM']
        lo, hi = [Fraction(int(p[k+'_num']),int(p[k+'_den'])) for k in ('lower','upper')]
        self.assertTrue(Fraction('0.99978108') <= lo <= hi <= Fraction('0.99978130'))

    def test_r2454(self):
        data = {r['method']:int(r['attained']) for r in rows('r2454-recall') if r['tau']=='0.8'}
        for start, expected in [('Kabsch',[4072,6282,7067]),('USalign forward',[5415,6887,7067])]:
            self.assertEqual([data[start+s] for s in ('',' + 1',' + 10')], expected)
