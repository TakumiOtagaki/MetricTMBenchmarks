"""Find when a common-score group first appears among models selected by deposited pLDDT."""
import argparse
import csv
import gzip
from math import comb
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.md_r2454_results import maximal_cliques


def run(a):
    with np.load(a.graph) as z:ids=z['id'];states=z['state']
    if np.any(states==0):raise ValueError('Complete threshold graph required')
    with gzip.open(a.metadata,'rt') as f:metadata={int(r['archive_id']):r for r in csv.DictReader(f)}
    score=np.array([float(metadata[u]['global_pLDDT'] or 'nan') for u in ids])
    good=np.isfinite(score);n=len(ids)
    starts=np.arange(n,dtype=np.int64);starts=n*starts-starts*(starts+1)//2
    flat=np.flatnonzero(states==1);x=np.searchsorted(starts,flat,side='right')-1;y=x+1+flat-starts[x]
    if np.any(~good[x]|~good[y]):raise ValueError('Some qualifying pair is missing a confidence score')
    groups=maximal_cliques(x,y,np.ones(len(x),dtype=bool))
    by_k={k:{g for h in groups if len(h)>=k for g in combinations(h,k)} for k in range(2,8)}
    with (a.folder/'confidence_first_group.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('members best_minimum_global_pLDDT available_models strictly_higher_models included_with_ties groups_at_first_cutoff example_models'.split())
        for k,rosters in sorted(by_k.items()):
            best=max(min(score[i] for i in h) for h in rosters)
            first=[h for h in rosters if min(score[i] for i in h)>=best]
            w.writerow((k,best,good.sum(),(score>best).sum(),(score>=best).sum(),len(first),' '.join(map(str,ids[list(min(first))]))))
    ranking=np.sort(score[good])[::-1]
    with (a.folder/'confidence_prefix.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('nominal_top_models pLDDT_threshold included_with_ties qualifying_pairs mean_pairs_uniform_subset_same_size isolated_in_prefix largest_mutually_similar_group'.split())
        for wanted in (10,50,100,250,500,1000,2000,4000,5000,5500,len(ranking)):
            minimum=ranking[wanted-1];include=score>=minimum
            both=include[x]&include[y];vertices=np.unique(np.r_[x[both],y[both]])
            biggest=max((k for k,rosters in by_k.items() if any(all(include[i] for i in h) for h in rosters)),default=1)
            w.writerow((wanted,minimum,include.sum(),both.sum(),len(flat)*comb(int(include.sum()),2)/comb(int(good.sum()),2),include.sum()-len(vertices),biggest))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('graph','metadata','folder'):p.add_argument(k,type=Path)
    run(p.parse_args())
