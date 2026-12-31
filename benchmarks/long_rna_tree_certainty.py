"""Enclose true complete-linkage cuts by enumerating interval-compatible merges."""
import argparse
import csv
import gzip
from functools import lru_cache
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from benchmarks.long_rna_cluster_cuts import ticks,UNIT


def partitions(component,adj,low,high,commute=False):
    # Only groups within one true single-linkage component can merge. Each
    # admissible terminal partition is an overapproximation of the true cut.
    nodes=list(component)
    if adj[np.ix_(nodes,nodes)].all():
        return {(tuple(nodes),)}
    visits=0

    @lru_cache(None)
    def edge(a,b):
        ix=np.ix_(a,b)
        if not adj[ix].all():
            return None
        return int(low[ix].max()),int(high[ix].max())

    @lru_cache(None)
    def go(parts):
        nonlocal visits
        visits+=1
        if visits>30000:
            raise OverflowError('enumeration budget')
        candidates=[(a,b,edge(a,b)) for a,b in combinations(parts,2) if edge(a,b) is not None]
        if not candidates:
            return frozenset([parts])
        if commute:
            # A strict mutual-nearest pair can be joined before disjoint
            # operations. Adding members to another group only increases
            # complete-linkage distance to either endpoint.
            for a,b,(_,upper) in candidates:
                incident=[v[0] for u,w,v in candidates if (a,b)!=(u,w) and
                          (a in (u,w) or b in (u,w))]
                if all(lower>upper for lower in incident):
                    new=tuple(sorted([p for p in parts if p!=a and p!=b]+[tuple(sorted(a+b))]))
                    return go(new)
        ceiling=min(v[1] for a,b,v in candidates)
        result=set()
        for a,b,(lo,_) in candidates:
            if lo>ceiling:
                continue
            new=tuple(sorted([p for p in parts if p!=a and p!=b]+[tuple(sorted(a+b))]))
            result.update(go(new))
        return frozenset(result)
    return go(tuple((k,) for k in nodes))


def maximal_clique_partitions(component,adj):
    """Every possible final cut is a clique partition with no mergeable groups."""
    full=(1<<len(component))-1
    nb=[sum(1<<j for j,b in enumerate(component) if adj[a,b]) for a in component]
    def cliques(group,choices):
        yield group
        while choices:
            bit=choices & -choices
            choices^=bit
            yield from cliques(group|bit,choices & nb[bit.bit_length()-1])
    def enumerate_parts(left,parts):
        if not left:
            yield tuple(tuple(component[j] for j in range(len(nb)) if g & (1<<j)) for g,h in parts)
            return
        bit=left & -left
        for g in cliques(bit,(left^bit) & nb[bit.bit_length()-1]):
            if any((g & h)==g for _,h in parts):
                continue
            h=full
            for j in range(len(nb)):
                if g & (1<<j):
                    h &= nb[j]
            yield from enumerate_parts(left^g,parts+[(g,h)])
    return list(enumerate_parts(full,[]))


def main(refined=False,competitors=False):
    folder=Path('results/tree-controls')
    possible={}
    with gzip.open('results/long-rna-pools/certificates.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['kind']=='lower':
                score=Fraction(int(r['numerator']),int(r['denominator']))
                possible[r['target'],int(r['i']),int(r['j'])]=ticks(score,True)
    with gzip.open('results/long-rna-pools/kabsch-lower-bounds.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            k=(r['target'],int(r['i']),int(r['j']))
            if k in possible:
                possible[k]=min(possible[k],ticks(Fraction(int(r['lower_num']),int(r['lower_den'])),True))
    tight = {}
    if competitors:
        refined=True
    if refined:
        with (folder/'edge-refinement.csv').open() as f:
            for r in csv.DictReader(f):
                tight[r['target'],int(r['i']),int(r['j'])]=int(r['distance_lower_ticks'])
        assert set(tight)==set(possible)
    filename = 'cut-certainty-refined.csv' if refined else 'cut-certainty.csv'
    if competitors:
        filename='cut-certainty-final.csv'
        for t in ('7PTQ','7PTS','7QDU'):
            with (folder/f'{t}-competitors.csv').open() as stream:
                for r in csv.DictReader(stream):
                    key=t,int(r['i']),int(r['j'])
                    tight[key]=max(tight[key],int(r['distance_lower_ticks']))
    with (folder/filename).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target first_frame size candidate_partitions method impossible_partition certified_disagreements_lower certified_disagreements_upper'.split())
        for file in sorted(folder.glob('7*.npz')):
            t=file.stem
            with np.load(file) as z:
                low=squareform(np.maximum(z['direct'],z['reverse']))
                high=squareform(z['upper'])
                mats=[squareform(z[k]) for k in ['one','five','upper']]
                mats[2]=mats[2]/UNIT
            n=len(low);adj=np.eye(n,dtype=bool)
            for (target,i,j),d in possible.items():
                if target==t:
                    adj[i,j]=adj[j,i]=True
                    high[i,j]=high[j,i]=min(high[i,j],d)
                    low[i,j]=low[j,i]=max(low[i,j],tight.get((target,i,j),0))
                    assert low[i,j]<=high[i,j]
            ncomp,lab=connected_components(adj,directed=False)
            assigned=[fcluster(linkage(squareform(m),method='complete'),np.sqrt(.2),criterion='distance') for m in mats]
            for labels in assigned:
                assert np.all(adj[labels[:,None]==labels])
            for c in range(ncomp):
                comp=np.flatnonzero(lab==c)
                if len(comp)==1:
                    continue
                try:
                    terminal=partitions(comp,adj,low,high,competitors)
                    count=str(len(terminal))
                except OverflowError:
                    terminal=maximal_clique_partitions(comp,adj) if refined else None
                    count=f'graph:{len(terminal)}' if refined else 'budget'
                    if refined and not terminal:
                        raise ArithmeticError('empty partition set')
                pairs=list(combinations(comp,2));a,b=zip(*pairs)
                for tag,labels in zip(['Kabsch-1','Kabsch-5','four-pivots'],assigned):
                    ours=labels[list(a)]==labels[list(b)]
                    if terminal is None:
                        # Only true edges can be grouped; both partitions
                        # separate every other pair in this component.
                        w.writerow([t,comp.min(),len(comp),'budget',tag,'',0,int(adj[list(a),list(b)].sum())])
                        continue
                    disagreements=[]
                    for partition in terminal:
                        ids={i:k for k,row in enumerate(partition) for i in row}
                        other=np.array([ids[a]==ids[b] for a,b in pairs])
                        disagreements.append((ours!=other).sum())
                    w.writerow([t,comp.min(),len(comp),count,tag,int(min(disagreements)>0),min(disagreements),max(disagreements)])
            f.flush()

    if competitors:
        with (folder/filename).open() as f:
            rows=list(csv.DictReader(f))
        with (folder/'cut-errors.csv').open('w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['target','method','minimum_disagreeing_pairs','maximum_disagreeing_pairs'])
            for t in sorted({r['target'] for r in rows}):
                for method in ('Kabsch-1','Kabsch-5','four-pivots'):
                    selected=[r for r in rows if (r['target'],r['method'])==(t,method)]
                    w.writerow([t,method,*[sum(int(r[key]) for r in selected) for key in
                               ('certified_disagreements_lower','certified_disagreements_upper')]])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refined', action='store_true')
    parser.add_argument('--competitors',action='store_true')
    main(**vars(parser.parse_args()))
