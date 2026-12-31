"""Certify Kabsch-tree merges by excluding every competing complete-linkage merge."""
import argparse
import csv
import gzip
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from time import process_time

import numpy as np
from benchmarks.adk_tree_compare import tree, matrix
from benchmarks.closest_leverage import conditional_upper
from benchmarks.long_rna_closure_stationary import kernel
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import fit,sites
from benchmarks.long_rna_cluster_cuts import ticks, UNIT
from benchmarks.md_adk_source import direct_trace, scale_interval
from scipy.spatial.distance import squareform


def cover(x,y,grid_x,grid_y,score,lib):
    # Every nonnegative choice of weights is valid for the weighted-SSE test.
    # The observed pose only helps choose informative weights.
    d=1.24*np.cbrt(len(x)-15)-1.8
    weights=np.ones((1,len(x),1))
    for _ in range(10):
        z=fit(x[None],y[None],weights)
        values=sites(z,y[None],d)
        weights=values[:,:,None]**2
    iw=np.rint(1024*weights.ravel()).astype(np.int64)
    floor=weighted_floor(grid_x,grid_y,iw)
    low,high=scale_interval(100000)
    q=Fraction(int(score*1000000),1000000)
    stats=np.zeros(4,np.int64)
    result=kernel(lib)(grid_x,grid_y,np.zeros_like(grid_x),len(x),low,high,20000,14,stats,q.numerator,q.denominator,iw,floor)
    if result not in (0,1):
        raise ArithmeticError('invalid pose cover')
    return ticks(q,False) if result else 0


def main(data,ledger,out,limit,library,block_size,triangle):
    x=direct_trace(data)[0]
    fine=np.rint(x*10**6).astype(np.int64)
    dlo,dhi=scale_interval(10**6)
    grid=np.rint(x*100000).astype(np.int64)
    lo,hi,_=matrix(ledger)
    if triangle:
        # Work in outward-rounded distance ticks. The same triangle inequality
        # is valid after each update, including when more than one pivot helps.
        for p in range(len(x)):
            row_lo, row_hi = lo[p].copy(), hi[p].copy()
            diff = row_lo[:,None] - row_hi[None,:]
            lo = np.maximum(lo, np.maximum(diff, diff.T))
            hi = np.minimum(hi, row_hi[:,None] + row_hi[None,:])
        assert (lo<=hi).all()
    with gzip.open(out/'pair-scores.csv.gz','rt') as f:
        z=tree(squareform([np.sqrt(max(0,1-float(r['kabsch5']))) for r in csv.DictReader(f)]),'complete')
    groups={k:[k] for k in range(len(x))}
    filename='prefix.csv' if block_size==1 else 'prefix-blocks.csv'
    if triangle:
        filename='triangle-'+filename
    with (out/filename).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('first_step block_size pairs distance_upper_ticks initially_competing tests cover_calls remaining_competitors seconds'.split())
        step=0
        while step<min(limit,len(z)):
            for width in range(1,min(block_size,limit-step,len(z)-step)+1):
                merges=[tuple(map(int,row[:2])) for row in z[step:step+width]]
                ends={u for pair in merges for u in pair}
                if len(ends)!=2*width or not ends.issubset(groups):
                    return
                height=max(int(hi[np.ix_(groups[a],groups[b])].max()) for a,b in merges)
                test=1-Fraction((height+2)**2,UNIT**2)
                tests=survivors=initial=calls=0;begin=process_time()
                for u,v in combinations(groups,2):
                    if tuple(sorted((u,v))) in merges:
                        continue
                    uu,vv=groups[u],groups[v]
                    cross=lo[np.ix_(uu,vv)]
                    if cross.max()>height:
                        continue
                    initial+=1
                    for k in np.argsort(-cross,axis=None):
                        i,j=uu[k//len(vv)],vv[k%len(vv)]
                        tests+=1
                        # A lower trial threshold can certify several future
                        # steps at once. Its choice cannot invalidate the bound.
                        trial=min(test,1-Fraction(int(hi[i,j])**2,UNIT**2)+Fraction(1,5000))
                        if test < Fraction(97,100):
                            trial=test
                        for cutoff in dict.fromkeys([trial,test]):
                            value=conditional_upper(fine[i],fine[j],dlo,dhi,cutoff)
                            cap=cutoff if value is None else max(cutoff,min(value,1))
                            low=ticks(cap,False)
                            lo[i,j]=lo[j,i]=max(lo[i,j],low)
                            if lo[i,j]>height:
                                break
                        if lo[i,j]<=height and library:
                            calls+=1
                            low=cover(x[i],x[j],grid[i],grid[j],test,library)
                            lo[i,j]=lo[j,i]=max(lo[i,j],low)
                        if lo[i,j]>hi[i,j]:
                            raise ArithmeticError('crossed interval')
                        if lo[i,j]>height:
                            break
                    else:
                        survivors+=1
                w.writerow([step+1,width,' '.join(f'{a}-{b}' for a,b in merges),height,initial,tests,calls,survivors,process_time()-begin]);f.flush()
                if not survivors:
                    for a,b in merges:
                        groups[len(x)+step]=groups.pop(a)+groups.pop(b)
                        step+=1
                    break
            else:
                return
        if step == len(z) and block_size > 1:
            name='triangle-merge-intervals.npz' if triangle else 'merge-intervals.npz'
            np.savez_compressed(out/name, lower=lo, upper=hi)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','ledger','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--limit',type=int,default=12)
    p.add_argument("--library",type=Path)
    p.add_argument("--block-size",type=int,default=1)
    p.add_argument('--triangle',action='store_true')
    main(**vars(p.parse_args()))
