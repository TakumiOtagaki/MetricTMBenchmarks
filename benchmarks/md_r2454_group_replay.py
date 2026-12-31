"""Independently verify a whole-pool R2454 group's pairwise and simultaneous feasible scores."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.fractional_source_grids import archived_decimals
from benchmarks.md_adk_consensus import propose
from benchmarks.md_common_quartet import placement
from benchmarks.md_r2454_poses import search
from benchmarks.md_verify_quartet import place,score
from benchmarks.test_split import SEED


def pose_record(r,t):
    fields='qx qy qz qw tx ty tz translation_den'.split()
    q=np.rint(Rotation.from_matrix(r).as_quat()*10**10).astype(np.int64)
    shift=np.rint(t*10**8).astype(np.int64)
    return dict(zip(fields,[*map(int,q),*map(int,shift),10**8]))


def run(archive,record,output):
    members=json.loads(record.read_text())['members']
    names=list(map(str,members))
    src=dict(archived_decimals('R2454',archive,set(names)))
    if set(src)!=set(names):raise ValueError('Missing original group members')
    x=np.stack([np.array(src[k],dtype=float) for k in names])
    n=len(x)
    precision=10**12
    i,j=np.triu_indices(n,1)
    initial=np.zeros((1541,22))
    triples=np.array(list(combinations(range(22),3)))
    initial[np.arange(len(triples))[:,None],triples]=1;initial[-1]=1
    fields='qx qy qz qw tx ty tz translation_den'.split()
    with (output/'group_pairwise.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('archive_i','archive_j','score_floor','denominator',*fields))
        ident=dict(qx=0,qy=0,qz=0,qw=1,tx=0,ty=0,tz=0,translation_den=1)
        for a,b in zip(i,j):
            rng=np.random.default_rng([SEED,members[a],members[b]])
            _,rot,trans=search(x[a],x[b],initial,rng.choice(len(triples),24,replace=False))
            row=pose_record(rot,trans)
            value=score(place(row,src[names[a]]),place(ident,src[names[b]]))
            nu=value.numerator*precision//value.denominator
            if 5*nu<4*precision:raise ArithmeticError(f'Independent pose for {names[a]}, {names[b]} short of .8')
            w.writerow((names[a],names[b],nu,precision,*(row[k] for k in fields)))
    rot,trans,minimum=propose(x,i,j,.8,.6)
    order=list(range(n))
    if minimum<.800005:
        best=minimum,order,rot,trans
        for offset in range(n):
            perm=order[offset:]+order[:offset]
            _,r,t,_,scores=placement(x[perm])
            if float(scores.min())>best[0]:best=float(scores.min()),perm,r,t
            if best[0]>.800005:break
        minimum,order,rot,trans=best
    exact={}
    with (output/'group_common_poses.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('archive_id',*fields))
        for k,idx in enumerate(order):
            row=pose_record(rot[k],trans[k]);name=names[idx]
            exact[name]=place(row,src[name])
            w.writerow((name,*(row[m] for m in fields)))
    centroid=sum(exact.values())/n
    attained=[]
    with (output/'group_common_scores.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('archive_i','archive_j','score_floor','denominator'))
        for a,b in [*((names[a],names[b]) for a,b in zip(i,j)),*((name,'mean') for name in names)]:
            v=score(exact[a],centroid if b=='mean' else exact[b])
            num=v.numerator*precision//v.denominator
            w.writerow((a,b,num,precision))
            if b!='mean':attained.append(num)
    print('Whole group size, minimum simultaneous score lower bound:',n,min(attained)/precision,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','record','output'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.archive,a.record,a.output)
