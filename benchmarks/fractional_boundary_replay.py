"""Resolve near-cutoff full-batch certificates on exact source-decimal site coordinates."""
import argparse
import csv
from decimal import Decimal
from math import isqrt
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from benchmarks.fractional_matching import EdgeSet,full_edges,penalties_for,sparse_edges
from benchmarks.fractional_pilot import DEST
from benchmarks.test_split import SEED,rna_scale

UNIT=10**18


def exact_bound(pair,terms,protein):
    # All source decimals are represented exactly at this scale.
    digits=max(12,max(-value.as_tuple().exponent for coords in pair for row in coords for value in row))
    unit=10**digits
    def coordinate(v):
        a,b=v.as_integer_ratio()
        q,r=divmod(a*unit,b)
        if r:
            raise ValueError('source decimal did not map exactly onto chosen grid')
        return q
    grid=[[[coordinate(v) for v in site] for site in coords] for coords in pair]
    L=len(grid[0])
    if protein:
        lo,hi=0,20*unit
        limit=(124*unit)**3*(L-15)
        while lo+1<hi:
            mid=(lo+hi)//2
            if (100*mid+180*unit)**3<limit:
                lo=mid
            else:
                hi=mid
        d=max(hi,unit//2)
    elif L<30:
        d=next(t for cut,t in [(11,3),(15,4),(19,5),(23,6),(29,7)] if L<=cut)*unit//10
    else:
        d=isqrt(9*unit**2*(2*L-1)//50)+1-5*unit//2
    total=0
    degree=[0]*L
    for (i,j),c in terms.items():
        if not 0<=i<j<L or c not in (1,2):
            raise ValueError('invalid certificate')
        degree[i]+=c
        degree[j]+=c
        a,b=[isqrt(sum((u-v)**2 for u,v in zip(x[i],x[j]))) for x in grid]
        g=max(0,abs(a-b)-1)
        if 3*g*g<=4*d*d:
            loss=2*UNIT*g*g//(4*d*d+g*g)
        else:
            h=g*g+4*d*d
            root=isqrt(h)
            loss=UNIT*(3*g-root-int(root*root<h))//(2*g)
        total+=c*loss
    if max(degree)>2:
        raise ValueError('invalid incident weight')
    den=2*L*UNIT
    return den-total,den


def recover_terms(pair,n,stage,protein):
    x,y=[np.asarray(v,dtype=float) for v in pair]
    L=len(x)
    d=max(.5,1.24*np.cbrt(L-15)-1.8) if protein else rna_scale(L)
    if stage=='forward2':
        rng=np.random.default_rng(SEED)
        rng.integers(n)
        edges=np.unique(np.sort(np.concatenate([rng.permutation(L)[:2*(L//2)].reshape(-1,2) for _ in range(2)]),axis=1),axis=0)
    elif stage in ('forward8','assignment_sparse'):
        edges=sparse_edges(L,n,SEED)
    else:
        edges=full_edges(L)
    graph=EdgeSet(L,edges)
    i,j=edges.T
    flat=L*i-i*(i+1)//2+j-i-1
    delta=abs(pdist(x)[flat]-pdist(y)[flat])
    if stage.startswith('assignment'):
        w=penalties_for(pdist(x)[flat],pdist(y)[flat],d)
        cert=graph.fractional(w)
        return {tuple(map(int,edges[k])):int(c) for k,c in zip(cert.ids,cert.twice)}
    free=np.ones(L,dtype=bool)
    terms={}
    for u in range(L):
        if not free[u]:
            continue
        candidates=np.flatnonzero((i==u)&free[j])
        if len(candidates):
            k=candidates[np.argmax(delta[candidates])]
            if delta[k]>0:
                free[j[k]]=False
                terms[int(u),int(j[k])]=2
    return terms


def run(tag,archive,dest):
    from benchmarks.fractional_source_grids import archived_decimals
    with (dest/(tag+'_cascade_near.csv')).open() as f:
        close=[r for r in csv.DictReader(f) if 5*int(r['score_upper_num'])>=4*int(r['score_upper_den'])]
    with (dest/(tag+'_roster.csv')).open() as f:
        roster={r['archive_identifier']:int(r['local_index']) for r in csv.DictReader(f)}
    needed={int(r[k]) for r in close for k in ('i','j')}
    data={}
    wanted = {k for k,ix in roster.items() if ix in needed}
    for key, dec in archived_decimals(tag,archive,wanted):
        ix = roster[key]
        if ix in data:
            raise ValueError('duplicate original model')
        data[ix] = [[Decimal(v) for v in line] for line in dec]
    if set(data)!=needed:
        raise ValueError('missing source coordinates')
    with (dest/(tag+'_cascade_boundary.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target i j stage numerator denominator verified edges'.split())
        for row in close:
            i,j=int(row['i']),int(row['j'])
            pair=[data[i],data[j]]
            terms=recover_terms(pair,len(roster),row['stage'],tag=='T1284')
            num,den=exact_bound(pair,terms,tag=='T1284')
            wr.writerow([tag,i,j,row['stage'],num,den,int(5*num<4*den),
                         ' '.join(f'{u}-{v}-{c}' for (u,v),c in sorted(terms.items()))])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',choices=['R2454','T1284'])
    p.add_argument('archive',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    args=p.parse_args()
    run(args.tag,args.archive,args.output)
