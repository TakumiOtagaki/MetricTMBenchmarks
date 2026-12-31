"""Check matching witnesses, pair identities and reported totals."""
import csv
import gzip
from pathlib import Path
import unittest

DATA=Path(__file__).resolve().parents[1]/'results'


class ThreeRules(unittest.TestCase):
    def test_rule_sets(self):
        root=DATA/'align-three'
        hits=[set() for _ in range(3)]
        counts=[[0]*6 for _ in range(3)]
        with gzip.open(root/'hits.csv.gz','rt') as a, gzip.open(DATA/'full42/certified.csv.gz','rt') as b:
            ref=csv.DictReader(b)
            for index,r in enumerate(csv.DictReader(a),1):
                truth=next(ref)
                key=tuple(r[k] for k in ['target','i','j'])
                if key!=tuple(truth[k] for k in ['target','i','j']):
                    self.fail('Different pair order')
                levels=list(map(int,(r['fixed'],r['ordered'],r['free'])))
                if (levels[0]==3)!=(truth['decision']=='A'):
                    self.fail('Fixed threshold mismatch')
                best=0
                for j,v in enumerate(levels):
                    if v==3:
                        hits[j].add(key)
                    best=max(best,v)
                    for k in range(3):
                        counts[k][j]+=int(v>k)
                        counts[k][j+3]+=int(best>k)
            self.assertEqual(index,481992)
            self.assertIsNone(next(ref,None))
        self.assertTrue(hits[0]<hits[1]<hits[2])
        with (root/'summary.csv').open() as f:
            summary=list(csv.DictReader(f))
        for k,r in enumerate(summary):
            rules=['fixed','ordered','free']
            self.assertEqual(counts[k],[int(r[x]) for x in rules+[t+'_union' for t in rules]])
        with (root/'by_target.csv').open() as f:
            lengths={r['target']:int(r['L']) for r in csv.DictReader(f)}
        seen={'ordered':set(),'free':set()}
        with gzip.open(root/'extra.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                key=tuple(r[k] for k in ['target','i','j'])
                self.assertNotIn(key,seen[r['rule']])
                seen[r['rule']].add(key)
                self.assertGreaterEqual(int(r['ticks']),800000000000)
                a,b=zip(*(map(int,p.split('-')) for p in r['sites'].split()))
                for v in (a,b):
                    self.assertEqual(len(v),len(set(v)))
                    self.assertTrue(0<=min(v)<=max(v)<lengths[key[0]])
                    if r['rule']=='ordered':
                        self.assertEqual(list(v),sorted(v))
        self.assertEqual(seen['ordered'],hits[1]-hits[0])
        self.assertEqual(seen['free'],hits[2]-hits[0])
