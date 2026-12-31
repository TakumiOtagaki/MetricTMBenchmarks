"""Cover the 98 verified AdK frames by representatives or by mutually compatible groups."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from benchmarks.md_r2454_results import maximal_cliques


def mask(items):
    return sum(1<<int(i) for i in items)


def ids(bits):
    while bits:
        small=bits&-bits
        yield small.bit_length()-1
        bits^=small


def population(bits):
    # Supports the benchmark's Python 3.9 interpreter.
    return bin(bits).count('1')


def minimum_cover(groups,n):
    full=(1<<n)-1
    by_vertex=[[k for k,g in enumerate(groups) if g>>i&1] for i in range(n)]
    if not all(by_vertex):
        raise ValueError('Some frames are absent from all possible groups')
    @lru_cache(None)
    def find(left,count):
        if not left:return ()
        if not count:return None
        pivot=min(ids(left),key=lambda i:len(by_vertex[i]))
        gain={k:population(groups[k]&left) for k in by_vertex[pivot]}
        for k in sorted(gain,key=lambda k:(-gain[k],k)):
            rest=left&~groups[k]
            if rest and count<=1:continue
            tail=find(rest,count-1)
            if tail is not None:return (k,*tail)
        return None
    for k in range(1,n+1):
        got=find(full,k)
        if got is not None:return got
    raise ArithmeticError('Finite cover not found')


def separated_sets(incompatible,n,k):
    # Pick k pairwise incompatible witnesses for the cover's lower bound.
    def search(chosen,candidates):
        if len(chosen)==k:return chosen
        for v in ids(candidates):
            candidates^=1<<v
            if population(candidates)<k-len(chosen)-1:return None
            result=search(chosen+(v,),candidates&incompatible[v])
            if result is not None:return result
        return None
    return search((),(1<<n)-1)


def contiguous_cover(adj):
    # The longest feasible prefix can replace the first interval of any
    # feasible contiguous partition without increasing the interval count.
    groups=[];a=0
    while a<len(adj):
        b=a
        while b+1<len(adj) and np.all(adj[a:b+1,b+1]):b+=1
        groups.append(tuple(range(a,b+1)))
        a=b+1
    return groups


def run(folder):
    with np.load(folder/'labels.npz') as z:
        x,y=z['i'],z['j']
        labels={tau:z[f'tau_{tau}'] for tau in (80,90,95)}
    n=98
    rows=[];rosters=[]
    for tau,state in labels.items():
        if (state==0).any():raise ValueError('Incomplete threshold graph')
        adj=np.eye(n,dtype=bool)
        adj[x,y]=adj[y,x]=state==1
        neighborhoods=[mask(np.flatnonzero(v)) for v in adj]
        reps=minimum_cover(neighborhoods,n)
        balls=[neighborhoods[k] for k in reps]
        disjoint=[mask(j for j in range(n) if neighborhoods[i]&neighborhoods[j]==0) for i in range(n)]
        separated=separated_sets(disjoint,n,len(reps))
        all_groups=maximal_cliques(x,y,state==1)
        for i in np.flatnonzero(adj.sum(axis=1)==1):all_groups.append((i,))
        maximal=[mask(group) for group in all_groups]
        select=minimum_cover(maximal,n)
        groups=contiguous_cover(adj)
        if len(groups)!=len(select):
            # Convert the chosen overlapping cliques to a disjoint partition.
            unused=(1<<n)-1
            groups=[]
            for k in select:
                groups.append(tuple(ids(maximal[k]&unused)))
                unused&=~maximal[k]
        incompatible=[mask(np.flatnonzero(~v)) for v in adj]
        independent=separated_sets(incompatible,n,len(select))
        format_ids=lambda group:' '.join(map(str,group or ()))
        rows.append((tau,len(reps),format_ids(reps),format_ids(separated),len(groups),format_ids(independent)))
        for a,k in enumerate(reps):
            rosters.append((tau,'representative',a+1,k,format_ids(ids(balls[a]))))
        for a,group in enumerate(groups):
            if not np.all(adj[np.ix_(group,group)]):raise ArithmeticError('Not a clique')
            rosters.append((tau,'pairwise',a+1,'',format_ids(group)))
        if set().union(*(set(g) for g in groups))!=set(range(n)) or sum(map(len,groups))!=n:
            raise ArithmeticError('Invalid partition')
    for name,cols,records in (
        ('cover_groups.csv','tau_percent minimum_representatives representative_frames disjoint_neighborhood_witness_frames minimum_pairwise_groups incompatible_witness_frames',rows),
        ('cover_group_members.csv','tau_percent kind group representative members',rosters)):
        with (folder/name).open('w') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(cols.split());w.writerows(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
