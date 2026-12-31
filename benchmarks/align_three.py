"""Warm-start three alignment rules at the same index-based superposition."""
from pathlib import Path
from time import process_time
import csv
from multiprocessing import get_context
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from benchmarks import align_search
from benchmarks.test_split import fit, rna_scale

PAIR=np.column_stack(np.triu_indices(152,1))
RULES=('fixed','ordered','free')


def select(z,y,d,rule):
    if rule=='fixed':
        return y,1/(1+np.sum(((z-y)/d)**2,axis=2))
    from scipy.spatial.distance import cdist
    weights=np.zeros(z.shape[:2])
    partners=np.zeros_like(y)
    for k,(u,v) in enumerate(zip(z,y)):
        q=cdist(u,v,'sqeuclidean')
        q/=d*d
        q+=1
        np.reciprocal(q,out=q)
        if rule=='ordered':
            a,b=align_search.match(q,True)
        else:
            a,b=linear_sum_assignment(q,maximize=True)
        weights[k,a]=q[a,b]
        partners[k,a]=v[b]
    return partners,weights


def solve(x,y,d,rule):
    z=fit(x,y,np.ones((1,x.shape[1],1)))
    dest,q=select(z,y,d,rule)
    first=q.mean(axis=1)
    for _ in range(10):
        z=fit(x,dest,(q*q)[:,:,None])
        dest,q=select(z,y,d,rule)
    final=q.mean(axis=1)
    assert np.all(final>=first-1e-9)
    return np.stack((first,final))


def work(item):
    t,k=item
    data=np.load(CACHE/(t+'.npy'))
    n=data.shape[1]
    d=rna_scale(n)
    pairs=PAIR[k::16]
    scores=np.empty((3,2,len(pairs)))
    times=np.zeros(3)
    for idx in range(0,len(pairs),128):
        i,j=pairs[idx:idx+128].T
        x,y=data[i],data[j]
        for r in np.roll(np.arange(3),k+idx//128):
            start=process_time()
            scores[r,:,idx:idx+len(i)]=solve(x,y,d,RULES[r])
            times[r]+=process_time()-start
    np.savez(OUT/f'{t}-{k}.npz',scores=scores,times=times)
    return t,k,times


if __name__=='__main__':
    CACHE,OUT,lib=map(Path,sys.argv[1:4])
    align_search.init(lib)
    with open('results/full42-bench/summary.csv') as f:
        targets=sorted(csv.DictReader(f),key=lambda r:-int(r['L']))
    with get_context('fork').Pool(16) as pool:
        for t,k,times in pool.imap_unordered(work,[(r['target'],k) for r in targets for k in range(16)]):
            print(t,k,*times,flush=True)
