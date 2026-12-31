"""Largest groups whose members all meet a fixed optimal-TM threshold."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.fractional_pilot import groups

DEST=Path('results/extended_study')


def maximum_clique(adjacency):
    """Depth-first exact search; coloring is only an upper bound on cardinality."""
    best=()
    def visit(clique,mask):
        nonlocal best
        if len(clique)>len(best):
            best=clique
        if len(clique)+bin(mask).count("1")<=len(best):
            return
        order=[];upper=[]
        uncolored=mask;color=0
        while uncolored:
            color+=1
            available=uncolored
            while available:
                bit=available&-available; v=bit.bit_length()-1
                order.append(v);upper.append(color)
                uncolored^=bit
                available &= ~bit & ~adjacency[v]
        for v,limit in zip(reversed(order),reversed(upper)):
            if len(clique)+limit<=len(best):
                return
            bit=1<<v
            visit(clique+(v,),mask&adjacency[v])
            mask^=bit
    visit((),(1<<len(adjacency))-1)
    return tuple(sorted(best))


def graph_bounds(state,labels,distinct):
    n=len(labels)
    lower=[0]*n;upper=[0]*n
    for (i,j),value in state.items():
        if distinct and labels[i]==labels[j]: continue
        for adj,take in [(lower,value=='A'),(upper,value!='R')]:
            if take: adj[i]|=1<<j;adj[j]|=1<<i
    c=maximum_clique(lower); possible=maximum_clique(upper)
    if len(possible)<len(c): raise ArithmeticError('upper graph does not contain lower graph')
    return c,possible


def load_stages(cover_files):
    state=defaultdict(dict)
    with gzip.open(DEST/'base_replay.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            state[r['target']][int(r['i']),int(r['j'])]=r['integer_label']
    yield 'original',state
    with gzip.open(DEST/'fractional/replay.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['method']=='dense_fractional' and int(r['strictly_below_4_over_5']):
                t=state[r['target']]; ij=int(r['i']),int(r['j'])
                if t[ij]=='A': raise ArithmeticError('conflicting pose')
                t[ij]='R'
    yield 'fractional',state
    for file in cover_files:
        with file.open() as f:
            for r in csv.DictReader(f):
                if not int(r['rejected']): continue
                t=state[r['target']];ij=int(r['i']),int(r['j'])
                if t[ij]=='A': raise ArithmeticError('conflicting certified pose')
                t[ij]='R'
        yield file.stem,state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path);p.add_argument('cover',nargs='*',type=Path)
    a=p.parse_args()
    models=groups(); scores=defaultdict(dict)
    with (DEST/'native_pose.csv').open() as f:
        for r in csv.DictReader(f): scores[r['target']][int(r['i'])]=float(r['usalign'])
    with a.output.open('x') as dest:
        w=csv.writer(dest,lineterminator='\n')
        w.writerow('stage target distinct_methods models known_yes known_no open clique_size possible_size members possible_members methods native_median pool_native_median'.split())
        for stage,pools in load_stages(a.cover):
            for target,edges in sorted(pools.items()):
                labels=[r['method'] for r in models[target]]
                if len(edges)!=len(labels)*(len(labels)-1)//2: raise ValueError(target)
                for distinct in (False,True):
                    c,hi=graph_bounds(edges,labels,distinct)
                    pool=[val for (i,j),val in edges.items() if not distinct or labels[i]!=labels[j]]
                    w.writerow([stage,target,int(distinct),len(labels),pool.count('A'),pool.count('R'),pool.count('U'),len(c),len(hi),
                                ' '.join(map(str,c)),' '.join(map(str,hi)),' '.join(sorted({labels[i] for i in c})),
                                np.median([scores[target][i] for i in c]),np.median(list(scores[target].values()))])


if __name__=='__main__': main()
