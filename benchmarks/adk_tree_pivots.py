"""Replay increasing pivot budgets on archived feasible AdK superpositions."""
import csv
import gzip
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from benchmarks.long_rna_cluster_cuts import ticks, UNIT
from benchmarks.lazy_complete_linkage import same_clades


def main():
    out = Path('results/adk-tree-comparison')
    with gzip.open(out/'pair-scores.csv.gz','rt') as f:
        rows = list(csv.DictReader(f))
    n = 98
    i,j = np.triu_indices(n,1)
    true = np.array([int(r['true80']) for r in rows],bool)
    ref = linkage([np.sqrt(1-float(r['kabsch5'])) for r in rows], method='complete')
    ref_labels = fcluster(ref,np.sqrt(.2),criterion='distance')
    within_ref = ref_labels[i] == ref_labels[j]
    feasible = np.zeros((n,n),dtype=np.int64)
    ledger = Path('reports/followup/md/AdK/adk_source_scores.csv.gz')
    with gzip.open(ledger,'rt') as f:
        for r in csv.DictReader(f):
            a,b = int(r['i']),int(r['j'])
            feasible[a,b] = feasible[b,a] = ticks(Fraction(int(r['lower_num']),int(r['lower_den'])),True)
    assert np.all(feasible[i,j] > 0)
    with open('results/long-rna-pools/adk-pivot-spokes.csv') as f:
        seed = list(dict.fromkeys(int(r['pivot']) for r in csv.DictReader(f)))
    pivots = []
    upper = np.full_like(feasible,UNIT)
    np.fill_diagonal(upper,0)
    nearest = np.full(n,UNIT,dtype=np.int64)
    with (out/'pivot-budget.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('pivots pair_inputs groups together true_within grouped_only_here grouped_only_in_reference correct_clades'.split())
        for k in range(1,n+1):
            p = seed[k-1] if k<=len(seed) else int(np.argmax(nearest))
            assert p not in pivots
            pivots.append(p)
            row = feasible[p]
            nearest = np.minimum(nearest,row)
            upper = np.minimum(upper,row[:,None]+row[None,:])
            if k not in (1,2,4,8,16,32,64,n):
                continue
            z = linkage(squareform(upper), method='complete')
            labels = fcluster(z,np.sqrt(.2)*UNIT,criterion='distance')
            within = labels[i] == labels[j]
            assert np.all(true[within])
            w.writerow([k,k*(n-k)+k*(k-1)//2,len(set(labels)),within.sum(),sum(true&within),
                        sum(within&~within_ref),sum(~within&within_ref),len(same_clades(z)&same_clades(ref))])


if __name__=='__main__':
    main()
