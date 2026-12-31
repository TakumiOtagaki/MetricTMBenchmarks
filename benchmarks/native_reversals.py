"""Audit possible reversals of displayed within-target scores using strict upper bounds."""
import csv
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

from benchmarks.native_order import HERE, rows


def audit(path):
    pools = defaultdict(list)
    for row in rows(HERE / 'bounds.csv'):
        pools[row['target']].append((row['model'], F(row['display']), F(row['lower']),
                                     F(row['upper'])))
    evidence = {}
    for r in rows(path):
        key = r['target'], r['model']
        assert key not in evidence and r['label'] in ('R', 'U')
        evidence[key] = r
    counts = Counter()
    queries = set()
    with (HERE / 'candidates.csv').open('w') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow('target x y display_x display_y lower_x lower_y cutoff status'.split())
        for target, pool in sorted(pools.items()):
            for y, dy, ly, uy in pool:
                xs = [(x, dx, lx) for x, dx, lx, _ in pool if dx < dy and lx > ly]
                if not xs:
                    continue
                tau = F(max(lx for _, _, lx in xs) * 10**6 // 1, 10**6)
                assert ly < tau <= uy
                key = target, y
                queries.add(key)
                r = evidence.get(key)
                if r:
                    assert F(r['tau_percent']) / 100 == tau and F(r['displayed']) == dy
                    assert F(int(r['pose_low_num']), int(r['pose_low_den'])) == ly
                    assert F(int(r['upper_num']), int(r['upper_den'])) == uy
                for x, dx, lx in xs:
                    if not r:
                        status = 'pending'
                    elif r['label'] == 'R' and lx >= tau:
                        status = 'reversed'
                    else:
                        status = 'open'
                    counts[status] += 1
                    w.writerow([target, x, y, f'{float(dx):.3f}', f'{float(dy):.3f}',
                                lx, ly, tau, status])
    assert evidence.keys() <= queries
    print(len(evidence), 'of', len(queries), 'queries processed', dict(counts))


if __name__ == '__main__':
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'extra.csv')
