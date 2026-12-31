"""Test distance triangle closure and exact single-linkage cuts on archived bounds."""
import csv
import gzip
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

UNIT = 10**7


def ticks(score,up):
    loss=1-score
    num=loss.numerator*UNIT**2
    d=loss.denominator
    lo=isqrt(num//d)
    return lo+int(up and lo*lo*d < num)


def components(adjacency):
    count,label=connected_components(adjacency,directed=False)
    return count,label[:,None]==label


def audit():
    src=Path('results/long-rna-pools')
    out=Path('results/long-rna-cluster-cuts')
    lengths={}
    with (src/'replay.csv').open() as f:
        for row in csv.DictReader(f):
            lengths[row['target']]=int(row['distinct'])
    lo={t:np.zeros((n,n),dtype=np.int64) for t,n in lengths.items()}
    hi={t:np.full((n,n),UNIT,dtype=np.int64) for t,n in lengths.items()}
    true={t:np.eye(n,dtype=bool) for t,n in lengths.items()}
    for t in lengths:
        np.fill_diagonal(hi[t],0)
    for name in ['certificates','assignment-bounds','assignment-full-bounds','kabsch-lower-bounds']:
        with gzip.open(src/(name+'.csv.gz'),'rt') as f:
            for r in csv.DictReader(f):
                t,i,j=r['target'],int(r['i']),int(r['j'])
                if name=='certificates':
                    kind=r['kind']; score=Fraction(int(r['numerator']),int(r['denominator']))
                    if kind=='lower':
                        assert score>=Fraction(4,5)
                        true[t][i,j]=true[t][j,i]=True
                elif name=='kabsch-lower-bounds':
                    kind='lower'; score=Fraction(int(r['lower_num']),int(r['lower_den']))
                else:
                    kind='upper'; score=Fraction(int(r['upper_num']),int(r['upper_den']))
                if kind=='upper':
                    v=max(lo[t][i,j],ticks(score,False)); lo[t][i,j]=lo[t][j,i]=v
                else:
                    v=min(hi[t][i,j],ticks(score,True)); hi[t][i,j]=hi[t][j,i]=v
    with (out/'cuts.csv').open('w') as out_file:
        w=csv.writer(out_file,lineterminator='\n')
        w.writerow('target tau pairs open_before triangle_accept triangle_reject open_after certain_components possible_components certain_together certain_apart undecided_memberships open_edges_inside_certain_component truth_components_at_0.8'.split())
        for t,n in lengths.items():
            lower,upper=lo[t],hi[t].copy()
            # Shortest paths concatenate upper bounds. Reverse triangles then
            # propagate every original lower bound along paths at both ends.
            for k in range(n):
                upper=np.minimum(upper,upper[:,k,None]+upper[k,None,:])
            strengthened=lower.copy()
            for k in range(n):
                strengthened=np.maximum(strengthened,lower[:,k,None]-upper[k,None,:])
            both=strengthened.copy()
            for k in range(n):
                both=np.maximum(both,strengthened[k,None,:]-upper[:,k,None])
            assert np.array_equal(both,both.T) and np.all(both<=upper)
            ix=np.triu_indices(n,1)
            for tau in (Fraction(3,5),Fraction(7,10),Fraction(4,5),Fraction(9,10)):
                radius=ticks(tau,False)
                near=upper<=radius
                far=both>radius
                na=(~(hi[t]<=radius))[ix]&near[ix]
                nr=(lower[ix]<=radius)&far[ix]
                opened=~(near|far)
                c,inside=components(near)
                p,possible=components(~far)
                truth_count=''
                if tau==Fraction(4,5):
                    truth_count,truth_same=components(true[t])
                    assert not (near&~true[t]).any() and not (far&true[t]).any()
                    assert not (inside&~truth_same).any() and not (truth_same&~possible).any()
                w.writerow([t,str(tau),len(ix[0]),sum((hi[t][ix]>radius)&(lower[ix]<=radius)),sum(na),sum(nr),opened[ix].sum(),c,p,inside[ix].sum(),(~possible)[ix].sum(),(possible&~inside)[ix].sum(),(opened&inside)[ix].sum(),truth_count])


if __name__=='__main__':
    audit()
