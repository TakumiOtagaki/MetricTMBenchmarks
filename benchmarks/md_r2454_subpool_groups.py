"""Count expected complete groups in a uniform subpool and bound their occurrence probabilities."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from benchmarks.md_r2454_results import maximal_cliques


def intersections(groups,k):
    # Sum over all r-subsets of binom(number of incident groups,2). An
    # unordered pair intersecting in s vertices contributes binom(s,r).
    exact={}
    for r in range(k-1,-1,-1):
        counts=Counter(subset for g in groups for subset in combinations(g,r))
        moments=sum(comb(v,2) for v in counts.values())
        exact[r]=moments-sum(comb(s,r)*v for s,v in exact.items())
    if min(exact.values())<0 or sum(exact.values())!=comb(len(groups),2):raise ArithmeticError('Overlap-count mismatch')
    return exact


def run(a):
    with np.load(a.graph) as z:ids=z['id'];state=z['state']
    n=len(ids);first=np.arange(n,dtype=np.int64);first=n*first-first*(first+1)//2
    fl=np.flatnonzero(state==1);i=np.searchsorted(first,fl,side='right')-1;j=i+1+fl-first[i]
    if np.any(state==0):raise ValueError('Complete threshold decisions required')
    maximal=maximal_cliques(i,j,np.ones(len(i),dtype=bool))
    with a.output.open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('population subset_size group_size distinct_groups expected_groups occurrence_lower occurrence_upper lower_fraction upper_fraction'.split())
        for k in range(3,8):
            groups={g for h in maximal if len(h)>=k for g in combinations(h,k)}
            shared=intersections(groups,k)
            for size in (250,1000):
                p=lambda m:Fraction(comb(size,m),comb(n,m))
                mean=len(groups)*p(k)
                joints=sum(v*p(2*k-s) for s,v in shared.items())
                lo=max(Fraction(0),mean-joints,mean**2/(mean+2*joints));hi=min(Fraction(1),mean)
                # Three maximum groups allow summing all inclusion-exclusion terms.
                if len(groups)==3:lo=hi=mean-joints+p(len(set.union(*(set(g) for g in groups))))
                w.writerow((n,size,k,len(groups),float(mean),float(lo),float(hi),str(lo),str(hi)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('graph',type=Path);p.add_argument('output',type=Path)
    run(p.parse_args())
