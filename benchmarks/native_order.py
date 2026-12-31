"""Compare every pair of submissions on the same target from certified score bounds."""
import csv
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

HERE = Path('results/native-order')


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def collect(grid, previous, out):
    # Grid searches that exhausted their budget supply no extra constraint.
    bounds = {}
    labels = {}
    for row in rows(grid):
        key = row['target'], row['model']
        lo = Fraction(int(row['pose_low_num']), int(row['pose_low_den']))
        hi = Fraction(int(row['upper_num']), int(row['upper_den']))
        score = Fraction(row['displayed'])
        assert bounds.setdefault(key, (lo, hi, score)) == (lo, hi, score)
        assert 0 <= lo <= hi <= 1
        tau = Fraction(row['tau_percent']) / 100
        if row['label'] == 'A':
            assert lo >= tau
        elif row['label'] == 'R':
            assert hi < tau
        else:
            assert row['label'] == 'U' and lo < tau <= hi
    for r in rows(previous):
        key = r['target'], r['model']
        lo, hi, score = bounds[key]
        assert lo == Fraction(int(r['pose_low_num']), int(r['pose_low_den']))
        assert hi == Fraction(int(r['upper_num']), int(r['upper_den']))
        assert score == Fraction(r['displayed']) and r['tau_percent'] == '80'
        assert r['label'] in ('A', 'R') and (lo >= Fraction(4,5)) == (r['label']=='A')
        labels[key] = r['label']
    assert labels.keys() == bounds.keys() and len(bounds) == 1405
    with out.open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target model display lower upper cutoff80'.split())
        for key, (lo, hi, score) in sorted(bounds.items()):
            w.writerow([*key, f'{float(score):.3f}', lo, hi, labels[key]])


def summarize(folder):
    per_target = defaultdict(list)
    for r in rows(folder/'bounds.csv'):
        per_target[r['target']].append((r['model'], Fraction(r['display']), Fraction(r['lower']),
                                        Fraction(r['upper']), r['cutoff80']))
    with (folder/'summary.csv').open('w') as f, (folder/'ranges.csv').open('w') as g:
        summary = csv.writer(f,lineterminator='\n')
        ranges = csv.writer(g,lineterminator='\n')
        summary.writerow('target models pairs separated_by_bounds extra_at_80 same_display_order resolved_display_ties reversed undecided'.split())
        ranges.writerow('target model rank_min rank_max'.split())
        for target, models in sorted(per_target.items()):
            n = len(models)
            lower, upper = [1]*n, [n]*n
            counts = [0]*6
            for i,j in combinations(range(n),2):
                if models[i][2] < models[j][2]:
                    i,j = j,i
                _, di, li, _, ai = models[i]
                _, dj, _, uj, aj = models[j]
                if li > uj:
                    counts[0] += 1
                elif ai=='A' and aj=='R':
                    counts[1] += 1
                else:
                    counts[5] += 1
                    continue
                counts[2 if di>dj else 3 if di==dj else 4] += 1
                upper[i] -= 1
                lower[j] += 1
            assert sum(counts[:2]) == sum(counts[2:5]) == n*(n-1)//2-counts[5]
            summary.writerow([target,n,n*(n-1)//2,*counts])
            for i,row in enumerate(models):
                assert lower[i] <= upper[i]
                ranges.writerow([target,row[0],lower[i],upper[i]])


if __name__ == '__main__':
    import sys
    if len(sys.argv)==3:
        collect(Path(sys.argv[1]),Path(sys.argv[2]),HERE/'bounds.csv')
    elif len(sys.argv)!=1:
        raise SystemExit('Expected either no arguments or GRID PREVIOUS')
    summarize(HERE)
