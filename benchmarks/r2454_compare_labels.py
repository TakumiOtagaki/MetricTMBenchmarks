"""Compare pair identities and isolated timings to the complete R2454 graphs."""
import argparse
import csv
import gzip
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np


def records(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as f:
        return list(csv.DictReader(f))


def identity(row):
    return tuple(sorted((int(row['model_i']), int(row['model_j']))))


def run(root, archive, dest):
    base = root/'r2454_comparison'
    runs = records(base/'isolated_repeats.csv')
    with np.load(archive) as z:
        ids, state = z['id'], z['state']
    index = {model: i for i, model in enumerate(ids)}
    high = {t: {identity(r) for r in records(root/f'r2454_high{t}'/'intervals.csv')} for t in (90, 91)}
    summary = []
    for tag in ('enriched250', 'frozen1000'):
        roster = [int(m) for m in (base/(tag+'.txt')).read_text().splitlines()]
        members = set(roster)
        n = len(roster)
        total = n * (n-1) // 2
        i, j = np.triu_indices(n, 1)
        positions = np.array([index[m] for m in roster])
        left, right = np.minimum(positions[i], positions[j]), np.maximum(positions[i], positions[j])
        states = state[left*(2*len(ids)-left-1)//2+right-left-1]
        if not np.isin(states, (-1, 1)).all():
            raise ValueError('unresolved in full graph')
        truth80 = {tuple(sorted((roster[i[k]], roster[j[k]]))) for k in np.flatnonzero(states == 1)}
        fit_rows = {m: records(base/(tag+'-fits')/(m+'_hits.csv.gz')) for m in ('US-align', 'Kabsch')}
        truth = {80: truth80, **{t: {(a,b) for a,b in hits if a in members and b in members}
                                for t,hits in high.items()}}
        certificate = set()
        with (base/(tag+'-80')/'pairs.csv').open() as f:
            rows = csv.DictReader(f)
            for (i, j), row in zip(combinations(range(n), 2), rows):
                if (int(row['i']), int(row['j'])) != (i, j) or row['label'] not in ('A','R'):
                    raise ValueError('certificate mismatch')
                if row['label'] == 'A':
                    certificate.add(tuple(sorted((roster[i], roster[j]))))
            if (i,j) != (n-2,n-1) or next(rows, None) is not None:
                raise ValueError('wrong pair count')
        for t in (80, 90, 91):
            if t != 80:
                retained = records(base/f'{tag}-{t}'/'retained.csv')
                if any(r['label'] not in ('A','R') for r in retained):
                    raise ValueError('unresolved in subset')
                certificate = {identity(r) for r in retained if r['label'] == 'A'}
            if certificate != truth[t]:
                raise ValueError('complete graph and subset disagree')
            for m in ('US-align', 'Kabsch', 'certified'):
                found = certificate if m == 'certified' else {identity(r) for r in fit_rows[m] if float(r['score']) >= t/100}
                repetitions = [r for r in runs if r['pool'] == tag and r['method'] == m and int(r['cutoff']) == t]
                if sorted(r['repeat'] for r in repetitions) != ['0','1'] or any(
                    int(r['pairs']) != total or int(r['qualifying']) != len(found) for r in repetitions):
                    raise ValueError('incomplete or inconsistent timing series')
                summary.append([tag, t/100, m, total, len(truth[t]), len(found), len(found & truth[t]),
                                len(truth[t] - found), len(found - truth[t]),
                                *[median(float(r[k]) for r in repetitions) for k in ('cpu_s','wall_s')]])
    with dest.open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('pool tau method pairs certified_positive returned recovered missed extra median_cpu_s median_wall_s'.split())
        out.writerows(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','archive','dest'):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    run(a.root,a.archive,a.dest)
