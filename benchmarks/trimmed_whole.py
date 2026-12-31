"""Whole-trace trimmed-SSE lower curves on 22-site R2454 audit pairs."""
import argparse
import csv
import gzip
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from metrictm import fit,refine
from benchmarks.trimmed_envelope import (
    envelope_loss, local_bounds, point_statistics, subset_sse, trim_only, trimmed_curve,
)


def split_curve(x,y,seed,partitions):
    n=len(x)
    combined=np.zeros(n+1)
    rng=np.random.default_rng(seed)
    for _ in range(partitions):
        blocks=np.array_split(rng.permutation(n),(n+10)//11)
        sums=np.zeros(1)
        for ids in blocks:
            block=trimmed_curve(x[ids],y[ids])[0] if len(ids)>1 else np.zeros(2)
            # For any retained subset of size k, assign its sites to the
            # blocks. Allowing each block its own optimum can only lower SSE.
            new=np.full(len(sums)+len(block)-1,np.inf)
            for j,v in enumerate(block):
                new[j:j+len(sums)]=np.minimum(new[j:j+len(sums)],sums+v)
            sums=new
        combined=np.maximum(combined,sums)
    return combined


@lru_cache(maxsize=None)
def drop_indices(n,t):
    return np.asarray(list(combinations(range(n),t)),dtype=np.int16).reshape(-1,t) if t else np.zeros((1,0),np.int16)


def retained_minimum(stat,drop,batch=512,return_subset=False):
    n=len(stat)
    ix=drop_indices(n,drop)
    total=stat.sum(axis=0)
    best=np.inf
    best_row=0
    for i in range(0,len(ix),batch):
        block=ix[i:i+batch]
        sums=total-stat[block].sum(axis=1)
        proper,_=subset_sse(sums,n-drop)
        j=proper.argmin()
        if proper[j]<best:
            best=proper[j]
            best_row=i+j
    if return_subset:
        keep=np.ones(n)
        keep[ix[best_row]]=0.
        return best,keep
    return best


def group_upper(curve):
    return 1-max(envelope_loss(curve),trim_only(curve))/(len(curve)-1)


def run(args):
    with np.load(args.coords) as z:
        source=z['grid']
        ids=z['model_id']
        units=int(z['units'])
    scale=(3*units+4)//5
    n=source.shape[1]
    if n!=22:
        raise ValueError('this transfer uses the 22-site R2454 trace and its scale')
    with args.roster.open() as f:
        rows=list(csv.DictReader(f))
    if args.limit:
        rows=rows[:args.limit]
    with gzip.open(args.out,'xt',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['i','j','archive_i','archive_j','local8','local12','split_upper',
                    *[f'drop_{t}' for t in range(args.drop+1)],'last_drop','local_s','split_s','whole_s','best_pose_score','best_pose_drop'])
        for row in rows:
            i,j=int(row['i']),int(row['j'])
            if int(ids[i])!=int(row['archive_i']) or int(ids[j])!=int(row['archive_j']):
                raise ValueError('archive identity mismatch')
            x,y=source[i]/scale,source[j]/scale
            seed=71+i*1009+j
            start=perf_counter()
            g8=local_bounds(x,y,1.,8,4,seed,combined_only=True,sparse=True)[0]
            g12=local_bounds(x,y,1.,12,4,seed,combined_only=True,sparse=True)[0]
            groups_done=perf_counter()
            curve=split_curve(x,y,seed,4)
            split=group_upper(curve)
            split_done=perf_counter()
            stat=point_statistics(x,y)
            scores=[]
            last=-1
            best=min(g8,g12,split)
            pose_score,pose_drop=0.,-1
            for t in range(args.drop+1):
                if best<.8:
                    scores.append('')
                    continue
                k=n-t
                required,keep=retained_minimum(stat,t,return_subset=True)
                feasible=refine(x,y,1.,fit(x,y,keep),iterations=32)
                if feasible>pose_score:
                    pose_score,pose_drop=feasible,t
                # The mean squared residual of the k smallest sites cannot
                # decrease with k, even if we minimize it across poses.
                curve[k:]=np.maximum(curve[k:],required*np.arange(k,n+1)/k)
                value=group_upper(curve)
                scores.append(value)
                best=min(best,value)
                last=t
            if pose_score>best+1e-8:
                raise ArithmeticError('attained pose exceeds the geometric certificate')
            w.writerow([i,j,ids[i],ids[j],g8,g12,split,*scores,last,groups_done-start,
                        split_done-groups_done,perf_counter()-split_done,pose_score,pose_drop])
            f.flush()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('coords',type=Path)
    p.add_argument('roster',type=Path)
    p.add_argument('--drop',type=int,default=6)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    if not 0<=args.drop<=8:
        p.error('choose at most eight omitted sites in this R2454 control')
    run(args)


if __name__=='__main__':
    main()
