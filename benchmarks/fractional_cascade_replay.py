"""Replay each new rejection in the optimized full-batch cascade from source grids."""
import argparse
import csv
import gzip
import hashlib
from collections import Counter
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist

from benchmarks.fractional_audit import replay
from benchmarks.fractional_cascade import STAGES, forward_reject, graph_arrays, matrix
from benchmarks.fractional_pilot import DEST,groups
from benchmarks.fractional_quantized import GRID,UNIT,assignment_sum,greedy_sums,pair_lengths,scale_upper
from benchmarks.test_split import SEED,index,matching,rna_scale,sites


def finer_terms(stage,graph,feat,i,j,rows=None,cols=None):
    off,v,flat=graph
    L=len(off)-1
    terms=Counter()
    if stage<3:
        free=np.ones(L,dtype=bool)
        for u in range(L):
            if not free[u]:
                continue
            best=0
            win=None
            for k in range(off[u],off[u+1]):
                diff=abs(feat[i,flat[k]]-feat[j,flat[k]])
                if free[v[k]] and diff>best:
                    win,best=k,diff
            if win is not None:
                free[v[win]]=False
                terms[u,int(v[win])]=2
    else:
        arcs={(u,int(v[k])) for u in range(L) for k in range(off[u],off[u+1])}
        for a,b in zip(rows,cols):
            pair=tuple(sorted((int(a),int(b))))
            if pair in arcs:
                terms[pair]+=1
    return terms


def micro_verify(terms,grid,i,j,d):
    def site_lengths(k):
        return {(a,b):isqrt(sum((int(u)-int(v))**2 for u,v in zip(grid[k,a],grid[k,b])))
                for a,b in terms}
    string=' '.join(f'{a}-{b}-{v}' for (a,b),v in terms.items())
    num,den=replay(string,site_lengths(i),site_lengths(j),grid.shape[1],d)
    return num,den


def audit(x,q,micro,d,protein,seed):
    n,L,_=x.shape
    if L>200 or np.max(abs(q))>500*GRID or np.max(abs(micro))>500*10**6:
        raise ValueError('outside audited integer range')
    dh=scale_upper(L,protein,GRID)
    dh_micro=scale_upper(L,protein,10**6)
    if dh>200000:
        raise ValueError('outside safe range of small-branch int64 product')
    feat=np.stack([pdist(v) for v in x])
    grid=pair_lengths(q)
    graphs=graph_arrays(L,n,seed)
    poses,old=index(x,seed)
    i,j=np.triu_indices(n,1)
    stage_at=np.zeros(len(i),dtype=np.int8)
    fallbacks=[]
    unverified=[]
    for first in range(0,len(i),512):
        ids=np.arange(first,min(first+512,len(i)))
        lower=sites(poses[i[ids]],poses[j[ids]],d).mean(axis=1)
        ids=ids[lower<.8]
        if len(ids):
            ids=ids[matching(old,i[ids],j[ids],d,L)>=.8]
        for h in range(5):
            if not len(ids):
                break
            graph=graphs[h if h<3 else h-2]
            off,v,flat=graph
            if h<3:
                take=forward_reject(feat,i[ids],j[ids],off,v,flat,d,L*(.2+1e-12))
                selected=ids[take]
                sums=greedy_sums(feat,grid,i[selected],j[selected],off,v,flat,dh)
                near=selected[5*sums<=2*L*UNIT]
                for p in near:
                    terms=finer_terms(h,graph,feat,i[p],j[p])
                    a,b=micro_verify(terms,micro,i[p],j[p],dh_micro)
                    fallbacks.append((int(i[p]),int(j[p]),h,a,b))
                    if 5*a>=4*b:
                        unverified.append((i[p],j[p],h))
            else:
                allow=np.zeros(feat.shape[1],dtype=bool)
                allow[flat]=True
                take=np.zeros(len(ids),dtype=bool)
                for z,p in enumerate(ids):
                    w=matrix(feat,i[p],j[p],off,v,flat,d)
                    rows,cols=linear_sum_assignment(w,maximize=True)
                    take[z]=w[rows,cols].sum()>2*L*(.2+1e-12)
                    if not take[z]:
                        continue
                    val=assignment_sum(grid,i[p],j[p],L,rows,cols,allow,dh)
                    if 5*val<=2*L*UNIT:
                        terms=finer_terms(h,graph,feat,i[p],j[p],rows,cols)
                        a,b=micro_verify(terms,micro,i[p],j[p],dh_micro)
                        fallbacks.append((int(i[p]),int(j[p]),h,a,b))
                        if 5*a>=4*b:
                            unverified.append((i[p],j[p],h))
            stage_at[ids[take]]=h+1
            ids=ids[~take]
    return stage_at,fallbacks,unverified


def run(path,raw,dest):
    if path.is_dir():
        tag='test42'
        models=groups()
        targets=sorted(models)
        def load(t):
            x=np.stack([np.load(path/(r['sha256']+'.npy')) for r in models[t]])
            return x,rna_scale(x.shape[1]),SEED+int(t,36)
    else:
        tag=path.stem
        targets=[tag]
        def load(t):
            with np.load(path) as f:
                x=f['coords']
            x=x[np.sort(np.random.default_rng(SEED).permutation(len(x))[:1000])]
            L=x.shape[1]
            return x,rna_scale(L) if t=='R2454' else max(.5,1.24*np.cbrt(L-15)-1.8),SEED
    with (dest/(tag+'_cascade.csv')).open() as f:
        expect={r['target']:r for r in csv.DictReader(f) if r['policy']=='cascade'}
    with (dest/(tag+'_cascade_replay.csv')).open('w') as f,(dest/(tag+'_cascade_near.csv')).open('w') as nf:
        wr,nw=csv.writer(f),csv.writer(nf)
        wr.writerow(['target','new_exclusions','coarse_verified','fine_verified','pending_after_fine_grid']+STAGES+['stage_sha256','verify_seconds'])
        nw.writerow(['target','i','j','stage','score_upper_num','score_upper_den'])
        for t in targets:
            x,d,seed=load(t)
            with np.load(raw/(t+'.npz')) as z:
                coarse,fine=z['coarse'],z['fine']
            start=perf_counter()
            stages,near,bad=audit(x,coarse,fine,d,t=='T1284',seed)
            elapsed=perf_counter()-start
            counts=np.bincount(stages,minlength=6)[1:]
            if t not in expect or any(counts[h]!=int(expect[t]['rejected_'+s]) for h,s in enumerate(STAGES)):
                raise ValueError(f'full-batch stage count mismatch {t}')
            total=sum(counts)
            wr.writerow([t,total,total-len(near),len(near)-len(bad),len(bad),*counts,hashlib.sha256(stages.tobytes()).hexdigest(),elapsed])
            nw.writerows([t,i,j,STAGES[h],a,b] for i,j,h,a,b in near)
            f.flush()
            print(t,total,len(near),len(bad),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('grids',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    a=p.parse_args()
    run(a.path,a.grids,a.output)
