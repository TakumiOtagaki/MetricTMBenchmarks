"""Independently check the complete-linkage topology from saved distance intervals."""
import csv
import gzip
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from benchmarks.lazy_complete_linkage import same_clades


def main():
    out = Path('results/adk-tree-comparison')
    with np.load(out/'merge-intervals.npz') as data:
        low, high = data['lower'], data['upper']
    assert (low <= high).all() and (low == low.T).all() and (high == high.T).all()
    with gzip.open(out/'pair-scores.csv.gz', 'rt') as stream:
        scores = list(csv.DictReader(stream))
    trees = {k: linkage([np.sqrt(max(0, 1-float(r[k]))) for r in scores], method='complete')
             for k in ('kabsch1', 'kabsch5')}
    pivots = np.loadtxt('results/long-rna-cluster-cuts/adk-tree.csv', delimiter=',', skiprows=1)
    from benchmarks.long_rna_cluster_cuts import UNIT
    pivots[:,2] /= UNIT
    n = len(low)
    groups = {i: (i,) for i in range(n)}
    with (out/'prefix-blocks.csv').open() as f:
        blocks = [r for r in csv.DictReader(f) if int(r['remaining_competitors']) == 0]
    step = 0
    certificates = []
    for row in blocks:
        assert step+1 == int(row['first_step'])
        width = int(row['block_size'])
        choices = [tuple(map(int, pair.split('-'))) for pair in row['pairs'].split()]
        assert len(choices) == width and len({k for pair in choices for k in pair}) == 2*width
        assert choices == [tuple(map(int, r[:2])) for r in trees['kabsch5'][step:step+width]]
        upper = max(high[np.ix_(groups[a], groups[b])].max() for a,b in choices)
        other = [low[np.ix_(groups[a], groups[b])].max() for a,b in combinations(groups, 2)
                 if (min(a,b), max(a,b)) not in choices]
        assert not other or min(other) > upper
        certificates.append([step+1, width, upper, min(other) if other else ''])
        for a,b in choices:
            groups[n+step] = groups.pop(a) + groups.pop(b)
            step += 1
    assert step == n-1 and len(groups) == 1
    with (out/'certified-merges.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['first_step','independent_merges','max_chosen_upper_ticks','min_competitor_lower_ticks'])
        w.writerows(certificates)
    trees['four-pivots'] = pivots
    ref = trees['kabsch5']
    i,j = np.triu_indices(n,1)
    with (out/'tree-errors.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['method','correct_nontrivial_clades','total_nontrivial_clades','tau','grouped_only_by_method','grouped_only_by_reference'])
        for name,z in trees.items():
            for t in (80,90,95):
                r = fcluster(ref,np.sqrt(1-t/100),criterion='distance')
                p = fcluster(z,np.sqrt(1-t/100),criterion='distance')
                # Labelled true T* >= tau edges independently establish each
                # true complete-link merge's position relative to the cut.
                G = {k: [k] for k in range(n)}
                good = np.eye(n,dtype=bool)
                good[i,j] = good[j,i] = [int(v[f'true{t}']) for v in scores]
                for k,(a,b,height,_) in enumerate(ref):
                    A,B = G[int(a)],G[int(b)]
                    assert bool(good[np.ix_(A,B)].all()) == (height<=np.sqrt(1-t/100))
                    G[n+k] = A+B
                a,b = (p[i]==p[j]), (r[i]==r[j])
                w.writerow([name,len(same_clades(z)&same_clades(ref)),n-2,t,int(sum(a&~b)),int(sum(b&~a))])


if __name__ == '__main__':
    main()
