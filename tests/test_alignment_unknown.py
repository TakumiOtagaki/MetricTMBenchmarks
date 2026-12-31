import csv
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import unittest

import numpy as np
from benchmarks import align_search as alg
from benchmarks.align_summary import summarize, through_pool, UNIT

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'results/align-rna'


class AlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as folder:
            lib=Path(folder)/'ordered.so'
            subprocess.run(['g++','-O2','-shared','-fPIC',str(ROOT/'benchmarks/ordered_pairs.cpp'),
                            '-o',str(lib)],check=True)
            alg.init(lib)

    def test_assignment(self):
        rng=np.random.default_rng(42)
        for m,n in [(2,4),(4,4),(5,3)]:
            q=rng.random((m,n))
            for ordered in [True,False]:
                scores=[q[i,j].sum()
                        for k in range(1,min(m,n)+1)
                        for i in combinations(range(m),k)
                        for j in (combinations if ordered else permutations)(range(n),k)]
                a,b=alg.match(q,ordered)
                self.assertAlmostEqual(q[a,b].sum(),max(scores))

    def test_motion_and_certificate(self):
        x=np.random.default_rng(7).integers(-15,15,(12,3))
        y=x[:,[2,0,1]]+[15,1,-40]
        for ordered in (True,False):
            z=y if ordered else y[::-1]
            initial,_,best,pose=alg.search(x,z,ordered)
            self.assertLessEqual(initial,best+1e-12)
            self.assertAlmostEqual(best,1.)
            grid=lambda t: t.astype(object)*10**30
            self.assertGreaterEqual(alg.verify(grid(x),grid(z),pose,ordered),UNIT-1)

    def test_pivot_boundary(self):
        self.assertEqual(through_pool([95*UNIT//100]*3,8*UNIT//10),3)
        self.assertEqual(through_pool([95*UNIT//100-1]*3,8*UNIT//10),0)

    def test_ledger(self):
        with TemporaryDirectory() as td:
            dest=Path(td)
            for f in ['panel.txt','lengths.csv','scores.csv']:
                (dest/f).symlink_to(DATA/f)
            summarize(dest)
            for f in ['counts.csv','via_1ehz.csv']:
                self.assertEqual((DATA/f).read_bytes(),(dest/f).read_bytes())
        with (DATA/'counts.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ('excluded','open','direct','new_via')),int(r['pairs']))
        ordered=[r for r in rows if r['rule']=='ordered']
        for k,expected in [('query',[2531,654,34]),('panel',[2235,585,188])]:
            self.assertEqual([int(r['alternating']) for r in ordered if r['pool']==k],expected)
        self.assertEqual([int(r['via']) for r in ordered if r['pool']=='all_via_query'],[132,40,5])

    def test_query_hit_overlap(self):
        with (DATA/'scores.csv').open() as stream:
            query = [r for r in csv.DictReader(stream) if r['x'] == '1ehz_A']
        self.assertEqual(len(query), 7382)
        for t, counts in [(6, (2531, 2535, 9, 2544)), (7, (654, 659, 0, 659)),
                          (8, (34, 34, 0, 34))]:
            ordered, free = [
                {r['y'] for r in query if int(r[col])*10 >= t*UNIT}
                for col in ('ordered_ticks', 'free_ticks')]
            self.assertEqual((len(ordered), len(free), len(ordered-free),
                              len(ordered | free)), counts)
