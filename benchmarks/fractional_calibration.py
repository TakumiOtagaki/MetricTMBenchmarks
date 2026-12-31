"""Compare calibrated and random eight-matchings on the original held-out Puzzle splits."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.fractional_cascade import forward_reject,matrix,warm
from benchmarks.fractional_pilot import DEST
from benchmarks.matching_selection import choose,distances
from benchmarks.test_split import SEED,fit,matching,refinement,rna_scale,sites

RULES=('random','selected','random_fractional','selected_fractional')


def run_one(training,coords,seed,rule):
    start=perf_counter()
    n,L,_=coords.shape
    d=rna_scale(L)
    edges,picks=choose(training,seed,rule.startswith('selected'))
    chosen=perf_counter()
    poses=fit(coords,training[:1],np.ones((1,L,1)))
    feat=distances(coords,edges)
    fractional=rule.endswith('_fractional')
    if fractional:
        unique=np.unique(np.sort(edges.reshape(-1,2),axis=1),axis=0)
        right=unique[:,1].copy()
        flat=np.arange(len(unique))
        off=np.r_[0,np.cumsum(np.bincount(unique[:,0],minlength=L))]
        compact=distances(coords,unique)
    i,j=np.triu_indices(n,1)
    state=np.zeros(len(i),dtype=np.int8)
    fit_count=0
    promoted=0
    for first in range(0,len(i),512):
        ids=np.arange(first,min(first+512,len(i)))
        ok=sites(poses[i[ids]],poses[j[ids]],d).mean(axis=1)>=.8
        state[ids[ok]]=1
        ids=ids[~ok]
        if len(ids):
            ub=matching(feat,i[ids],j[ids],d,L)
            state[ids[ub<.8]]=-1
            ids=ids[ub>=.8]
        if fractional and len(ids):
            hit=forward_reject(compact,i[ids],j[ids],off,right,flat,d,L*(.2+1e-12))
            rest=np.flatnonzero(~hit)
            for k in rest:
                p=ids[k]
                w=matrix(compact,i[p],j[p],off,right,flat,d)
                a,b=linear_sum_assignment(w,maximize=True)
                hit[k]=w[a,b].sum()>2*L*(.2+1e-12)
            promoted+=np.count_nonzero(hit)
            state[ids[hit]]=-1
            ids=ids[~hit]
        fit_count+=len(ids)
        if len(ids):
            x,y=coords[i[ids]],coords[j[ids]]
            init=sites(fit(x,y,np.ones((1,L,1))),y,d)
            lower=init.mean(axis=1)
            active=lower<.8
            if active.any():
                lower[active]=refinement(x[active],y[active],d,init[active])
            state[ids[lower>=.8]]=1
    return state,[chosen-start,perf_counter()-start,fit_count,promoted,' '.join(map(str,picks))]


def run(files,dest):
    warm()
    with Path('results/matching_selection/runs.csv').open() as f:
        expected={(r['target'],int(r['split']),r['policy']):r for r in csv.DictReader(f)}
    with (dest/'calibration.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target split repeat policy selection_s total_s fit_pairs added_after_eight selected_ids accepted rejected open gained_vs_random lost_vs_random sha256'.split())
        for src in files:
            with np.load(src) as archive:
                x=archive['coords']
            perm=np.random.default_rng(SEED).permutation(len(x))
            for k,part in enumerate(perm[:996].reshape(3,332)):
                train,test=x[part[:32]],x[part[32:]]
                refhash={}
                for rep in range(3):
                    found={}
                    shift=(k+rep)%4
                    for method in RULES[shift:]+RULES[:shift]:
                        state,stats=run_one(train,test,SEED+k,method)
                        digest=hashlib.sha256(state.tobytes()).hexdigest()
                        if method in refhash and digest!=refhash[method]:
                            raise ValueError('repetition changed decisions')
                        refhash[method]=digest
                        found[method]=(state,stats,digest)
                    ref=found['random'][0]
                    for method,(state,stats,digest) in found.items():
                        if not np.array_equal(ref==1,state==1):
                            raise ValueError('lost known positive')
                        counts=tuple(np.count_nonzero(state==s) for s in (1,-1,0))
                        if method in ('random','selected'):
                            row=expected[src.stem,k,method]
                            if counts[:2]!=(int(row['accepted']),int(row['rejected'])):
                                raise ValueError('original comparison mismatch')
                        gains=np.count_nonzero((state==-1)&(ref!=-1))
                        losses=np.count_nonzero((state!=-1)&(ref==-1))
                        wr.writerow([src.stem,k,rep,method,*stats,*counts,gains,losses,digest])
                    f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--output',type=Path,default=DEST)
    a=p.parse_args()
    run(a.inputs,a.output)
