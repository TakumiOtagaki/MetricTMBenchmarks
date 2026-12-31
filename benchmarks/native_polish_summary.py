"""Separate numerical reordering from reversals certified by pose bounds."""
import csv
from collections import defaultdict
from itertools import combinations
from statistics import median

from benchmarks.native_order import HERE, rows


def summarize():
    pool = defaultdict(dict)
    for r in rows(HERE / 'polish.csv'):
        pool[r['target']][r['model']] = tuple(float(r[k]) for k in
            ('usalign', 'usalign_plus_10', 'kabsch_plus_10'))
    display = {r['model']: int(r['display'].replace('.', '')) for r in rows(HERE/'bounds.csv')}
    assert set(display) == {m for p in pool.values() for m in p}
    cert = {(r['x'],r['y']) for r in rows(HERE/'candidates.csv') if r['status']=='reversed'}
    with (HERE / 'polish_summary.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(('target n median_gain max_gain gain_ge_0.001 order_flips '
                    'display_reversed_after_polish certified us_agrees polished_agrees '
                    'ordinary_start_agrees').split())
        total = [0]*7
        all_gains = []
        for t, scores in sorted(pool.items()):
            gains = [p-u for u,p,_ in scores.values()]
            all_gains.extend(gains)
            counts = [sum(v>=.001 for v in gains)] + [0]*6
            for a,b in combinations(scores,2):
                if display[a]>display[b]:
                    a,b=b,a
                u,p,k = (x-y for x,y in zip(scores[a],scores[b]))
                counts[1] += max(u,p)>1e-8 and min(u,p)<-1e-8
                counts[2] += display[a]<display[b] and p>1e-8
                if (a,b) in cert:
                    counts[3] += 1
                    for i,v in enumerate([u,p,k],4):
                        counts[i] += v>1e-8
            total = [a+b for a,b in zip(total,counts)]
            w.writerow([t,len(gains),median(gains),max(gains),*counts])
        assert total[3] == len(cert)
        w.writerow(['total',len(all_gains),median(all_gains),max(all_gains),*total])


if __name__ == '__main__':
    summarize()
