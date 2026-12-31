"""Condition trimmed whole-chain energy curves on a specified site's TM contribution."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from benchmarks.full_trimmed_curve import full_curve,half_tables,sorted_sum_candidates
from benchmarks.trimmed_envelope import point_statistics,subset_sse


def membership_masks(block):
    n=len(block)
    out=np.zeros(2**n,np.int64)
    for bit,site in enumerate(block):
        step=1<<bit
        out[step:2*step]=out[:step]+(1<<int(site))
    return out


def update_curves(include,exclude,k,subsets,costs,nbits):
    for site in range(nbits):
        here=(subsets&(1<<site))!=0
        if np.any(here):
            include[site,k]=min(include[site,k],costs[here].min())
        if np.any(~here):
            exclude[site,k]=min(exclude[site,k],costs[~here].min())


def single_anchor_curves(x,y,seed):
    n=len(x)
    e,split,_,_,groups=full_curve(x,y,seed,True)
    stat=point_statistics(x,y)
    sa,ca,ea,_=half_tables(stat,split[0])
    sb,cb,eb,_=half_tables(stat,split[1])
    aa=[np.flatnonzero(ca==k) for k in range(len(split[0])+1)]
    bb=[np.flatnonzero(cb==k) for k in range(len(split[1])+1)]
    bb=[ix[np.argsort(eb[ix])] for ix in bb]
    ma,mb=map(membership_masks,split)
    inc=np.full((n,n+1),np.inf)
    exc=np.full_like(inc,np.inf)
    inc[:,1]=exc[:,0]=exc[:,1]=0.
    inc[:,n]=e[n]
    used=0
    for k in range(2,n):
        g=set(groups[k])
        outside=set(range(n))-g
        near=[sorted(g)]+[sorted(g-{i}|{j}) for i in g for j in outside]
        sums=stat[np.asarray(near)].sum(axis=1)
        masks=np.sum(1<<np.asarray(near),axis=1)
        vals=subset_sse(sums,k)[0]
        update_curves(inc,exc,k,masks,vals,n)
        for i,A in enumerate(aa):
            if not 0<=k-i<len(bb):
                continue
            cut=max(inc[:,k].max(),exc[:,k].max())
            for ia,ib in sorted_sum_candidates(A,bb[k-i],ea,eb,cut):
                masks=ma[ia]|mb[ib]
                low=ea[ia]+eb[ib]
                improve=np.zeros(len(ia),dtype=bool)
                for site in range(n):
                    pos=(masks&(1<<site))!=0
                    improve|=(pos&(low<inc[site,k]))|(~pos&(low<exc[site,k]))
                if np.any(improve):
                    vals=subset_sse(sa[ia[improve]]+sb[ib[improve]],k)[0]
                    update_curves(inc,exc,k,masks[improve],vals,n)
                    used+=len(vals)
    np.testing.assert_allclose(np.minimum(inc,exc),np.tile(e,(n,1)),atol=1e-7)
    return inc[:,1:],exc[:,:-1],used


@njit(cache=True)
def integral(e):
    hull=np.empty(len(e),np.int64)
    count=0
    for k in range(len(e)):
        while count>=2:
            a,b=hull[count-2],hull[count-1]
            if (e[b]-e[a])*(k-b)<=(e[k]-e[b])*(b-a):
                break
            count-=1
        hull[count]=k
        count+=1
    value=0.
    for j in range(1,count):
        a,b=hull[j-1],hull[j]
        delta=e[b]-e[a]
        length=b-a
        value+=length*delta/(length+delta)
    return value


@njit(cache=True)
def conditional_ranges(inc,exc,bins,tau=.8):
    n=inc.shape[0]
    lo=np.full(n,bins,np.int64)
    hi=np.zeros(n,np.int64)
    worst=np.full(n,-np.inf)
    for a in range(n):
        for b in range(bins):
            smax=(bins-b)/b if b else np.inf
            e=np.maximum(exc[a],inc[a]-smax)
            ub=1-(1-(b+1)/bins+integral(e))/n
            worst[a]=max(worst[a],ub)
            if ub>=tau-1e-10:
                lo[a]=min(lo[a],b)
                hi[a]=max(hi[a],b+1)
    return lo,hi,worst


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('grid',type=Path)
    p.add_argument('rosters',type=Path,nargs='+')
    p.add_argument('--bins',type=int,default=512)
    args=p.parse_args()
    with np.load(args.grid) as z:
        x=z['grid']/180000
        names=z['model_id']
    todo={}
    for roster in args.rosters:
        with roster.open() as handle:
            for row in csv.DictReader(handle):
                if 'rigid200000' in roster.name and int(row['rejected']):
                    continue
                i,j=int(row['i']),int(row['j'])
                todo[i,j]=1
    conditional_ranges(np.zeros((2,2)),np.zeros((2,2)),4)
    with gzip.open(args.out,'xt',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['i','j','archive_i','archive_j','upper','bins','lo','hi','svds','geometry_s','bins_s','include','exclude'])
        for i,j in todo:
            start=perf_counter()
            inc,exc,count=single_anchor_curves(x[i],x[j],71+i*1009+j)
            ready=perf_counter()
            lo,hi,ub=conditional_ranges(inc,exc,args.bins)
            w.writerow([i,j,names[i],names[j],ub.min(),args.bins,' '.join(map(str,lo)),' '.join(map(str,hi)),
                        count,ready-start,perf_counter()-ready,json.dumps(inc.tolist(),separators=(',',':')),
                        json.dumps(exc.tolist(),separators=(',',':'))])
            out.flush()


if __name__=='__main__':
    main()
