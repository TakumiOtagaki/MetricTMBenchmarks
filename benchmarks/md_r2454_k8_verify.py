"""Reconstruct the frozen graph and independently enumerate all possibly positive eight-subsets."""
import argparse
import csv
import gzip
import hashlib
import heapq
import json
from itertools import combinations
from pathlib import Path
from time import process_time

import numpy as np


def verify(folder,curvature):
    tick=process_time()
    with np.load(folder/'full_labels.npz') as z:state=z['state'];ids=z['id']
    index={int(name):k for k,name in enumerate(ids)};n=len(ids)
    def flat(a,b):
        i,j=sorted((index[a],index[b]));return n*i-i*(i+1)//2+j-i-1
    for name in ('rotation_fast','rotation_deep'):
        with np.load(folder/(name+'.npz')) as z:
            neg=z['flat'][z['negative'].astype(bool)]
            if np.any(state[neg]!=0):raise ArithmeticError('Inconsistent rotation roster')
            state[neg]=-1
    with (folder/'before_k8.json').open() as f:meta=json.load(f)
    for name,count,*_ in meta['stages']:
        source=curvature if name==curvature.name else folder/name
        seen=0
        with source.open() as f:
            for h,r in enumerate(csv.DictReader(f)):
                if h==count:break
                a,b=int(r['archive_i']),int(r['archive_j']);key=flat(a,b)
                val=int(r['certified']) if 'certified' in r else {'A':1,'R':-1,'U':0}[r['answer']]
                if val and state[key] not in (0,val):raise ArithmeticError('Conflicting certificates')
                if val:state[key]=val
                seen+=1
        if seen!=count:raise ArithmeticError('Missing snapshot source prefix')
    digest=hashlib.sha256(state.tobytes()).hexdigest()
    if digest!=meta['sha256']:raise ArithmeticError('Snapshot digest differs')
    with np.load(folder/'before_k8.npz') as z:
        np.testing.assert_array_equal(ids,z['id']);np.testing.assert_array_equal(state,z['state'])
    starts=np.arange(n,dtype=np.int64);starts=n*starts-starts*(starts+1)//2
    links=np.flatnonzero(state>=0)
    x=np.searchsorted(starts,links,side='right')-1;y=x+1+links-starts[x]
    adjacency=[set() for _ in ids]
    for a,b in zip(x.tolist(),y.tolist()):adjacency[a].add(b);adjacency[b].add(a)
    # Independent ordered-intersection enumeration, with only cardinality pruning.
    heap=[(len(row),v) for v,row in enumerate(adjacency)];heapq.heapify(heap)
    live=set(range(n));ordered=[]
    while heap:
        degree,v=heapq.heappop(heap)
        if v not in live or len(adjacency[v]&live)!=degree:continue
        live.remove(v);ordered.append(v)
        for a in adjacency[v]&live:heapq.heappush(heap,(len(adjacency[a]&live),a))
    rank={v:k for k,v in enumerate(ordered)}
    forward=[{h for h in row if rank[h]>rank[v]} for v,row in enumerate(adjacency)]
    possible=set()
    def visit(chosen,cand):
        if len(chosen)==8:
            group=tuple(sorted(int(ids[v]) for v in chosen))
            if group in possible:raise ArithmeticError('Duplicate subset')
            possible.add(group);return
        if len(cand)<8-len(chosen):return
        for v in cand:visit((*chosen,v),cand&forward[v])
    for v in ordered:visit((v,),forward[v])
    with (folder/'k8_cuts.csv').open() as f:
        cuts={tuple(sorted((int(r['archive_i']),int(r['archive_j'])))) for r in csv.DictReader(f) if int(r['certified'])==-1}
    reported=set()
    with gzip.open(folder/'k8_candidates.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            group=tuple(sorted(map(int,r['members'].split())))
            cut=tuple(sorted((int(r['excluded_i']),int(r['excluded_j']))))
            if cut not in cuts or not set(cut)<=set(group):raise ArithmeticError('Invalid hitting certificate')
            reported.add(group)
    if possible!=reported:raise ArithmeticError('Independent group enumeration differs')
    with (folder/'group_common_scores.csv').open() as f:
        witnesses={tuple(sorted((int(r['archive_i']),int(r['archive_j'])))) for r in csv.DictReader(f)
                   if r['archive_j']!='mean' and 5*int(r['score_floor'])>=4*int(r['denominator'])}
    members=sorted({v for p in witnesses for v in p})
    if len(members)!=7 or set(combinations(members,2))!=witnesses:raise ArithmeticError('Incomplete lower-bound witness')
    result=dict(snapshot_digest=digest,snapshot_open=int(np.count_nonzero(state==0)),eight_cliques=len(possible),fresh_negative_edges=len(cuts),seven_member_simultaneous_witness=members,
                maximum_compatible_group_size=7,independent_enumeration_and_checks_cpu_s=process_time()-tick)
    (folder/'k8_independent.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('curvature',type=Path)
    a=p.parse_args();verify(a.folder,a.curvature)
