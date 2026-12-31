"""Identify which new threshold decisions require fractional, rather than integral, weights."""
import argparse
import csv
import gzip
from collections import defaultdict
from functools import lru_cache
from math import isqrt
from pathlib import Path

import networkx as nx
import numpy as np

from benchmarks.fractional_audit import UNIT,edge_lower,scale_upper
from benchmarks.fractional_matching import full_edges,sparse_edges
from benchmarks.fractional_pilot import DEST
from benchmarks.test_split import SEED


def edge_upper(g,d):
    if 3*g*g<=4*d*d:
        n=2*UNIT*g*g
        den=4*d*d+g*g
    else:
        n=UNIT*(3*g-isqrt(g*g+4*d*d))
        den=2*g
    return (n+den-1)//den


def exact_matching(edges,weights):
    if not __debug__:
        raise ValueError('enable integer dual checks in networkx')
    graph=nx.Graph()
    graph.add_weighted_edges_from((int(i),int(j),int(w)) for (i,j),w in zip(edges,weights))
    found=sorted(tuple(sorted(edge)) for edge in nx.max_weight_matching(graph))
    return found,sum(graph[i][j]['weight'] for i,j in found)


def subset_optimum(length,edges,values):
    """Independent enumeration of integer matching weights on small graphs."""
    adjacent=[[] for _ in range(length)]
    for (u,v),w in zip(edges,values):
        adjacent[int(u)].append((int(v),int(w)))
        adjacent[int(v)].append((int(u),int(w)))

    @lru_cache(None)
    def best(mask):
        if not mask:
            return 0
        bit=mask & -mask
        node=bit.bit_length()-1
        rest=mask ^ bit
        return max([best(rest)]+[w+best(rest^(1<<v)) for v,w in adjacent[node] if rest & (1<<v)])

    return best((1<<length)-1)


def floors(grid):
    n,L,_=grid.shape
    # Integer micron coordinates are bounded by 500 Angstrom per axis, so the
    # largest squared endpoint distance is 3e18 and fits signed int64.
    if np.max(abs(grid))>500000000:
        raise ValueError('coordinate range')
    x,y=np.triu_indices(L,1)
    result=[]
    for model in grid:
        diff=model[x]-model[y]
        sq=(diff*diff).sum(axis=1)
        result.append([isqrt(int(v)) for v in sq])
    return np.array(result,dtype=np.int64)


def run(grids,dest):
    candidates={}
    with gzip.open(dest/'bounds.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            for kind in ('sparse','dense'):
                if float(r[kind+'_fractional'])<.8<=float(r[kind+'_greedy']):
                    candidates[r['target'],r['i'],r['j'],kind]=float(r[kind+'_fractional'])
    by=defaultdict(list)
    with gzip.open(dest/'witnesses.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['method'].endswith('_fractional'):
                kind=r['method'].split('_')[0]
                key=(r['target'],r['i'],r['j'],kind)
                if key in candidates:
                    terms=[tuple(map(int,e.split('-')[:2])) for e in r['residue_i-residue_j-numerator'].split()]
                    by[r['target']].append((int(r['i']),int(r['j']),kind,terms))
    if sum(map(len,by.values()))!=len(candidates):
        raise ValueError('missing fractional witness')
    with (dest/'integral_attribution.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target i j graph outcome integral_lower_num integral_upper_num threshold_num common_den integral_witness_edges'.split())
        for target,cases in sorted(by.items()):
            with np.load(grids/(target+'.npz')) as z:
                fine=z['fine']
            n,L,_=fine.shape
            lengths=floors(fine)
            low_d=scale_upper(L)-(L>=30)
            high_d=scale_upper(L)
            graphs={'sparse':sparse_edges(L,n,SEED+int(target,36)),'dense':full_edges(L)}
            for i,j,kind,terms in cases:
                delta=abs(lengths[i]-lengths[j])
                def lowers(edges):
                    return [edge_lower(max(0,int(delta[L*a-a*(a+1)//2+b-a-1])-5),high_d) for a,b in edges]
                certificate,lower=exact_matching(terms,lowers(terms))
                upper=None
                label='integral_on_fractional_support'
                if 5*lower<=L*UNIT:
                    edges=graphs[kind]
                    uppers=[edge_upper(int(delta[L*a-a*(a+1)//2+b-a-1])+5,low_d) for a,b in edges]
                    candidate,upper=exact_matching(edges,uppers)
                    if L<=15 and subset_optimum(L,edges,uppers)!=upper:
                        raise ValueError('subset enumeration disagrees with blossom')
                    lower_candidate=sum(lowers(candidate))
                    if lower_candidate>lower:
                        certificate,lower=candidate,lower_candidate
                    if 5*lower>L*UNIT:
                        label='integral_on_full_graph'
                    elif 5*upper<=L*UNIT:
                        label='requires_fractional'
                    else:
                        label='numerically_unresolved'
                # Bounds and threshold are for 5*sum(edge shortfalls), all with
                # the same denominator UNIT. An empty upper field means that an
                # explicit feasible integral witness already sufficed.
                wr.writerow([target,i,j,kind,label,5*lower,'' if upper is None else 5*upper,
                             L*UNIT,UNIT,' '.join(f'{a}-{b}' for a,b in certificate)])
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('grids',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    a=p.parse_args()
    run(a.grids,a.output)
