"""Full 22-site trimmed Kabsch curve, with lower bounds from two disjoint blocks."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.trimmed_envelope import envelope_loss,point_statistics,subset_sse,trim_only
from metrictm import fit,score


def masks(n):
    # Deterministic binary mask order is also used by the source replay.
    return ((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(float)


def half_tables(stat,ids):
    bits=masks(len(ids))
    sizes=bits.sum(axis=1).astype(int)
    sums=bits@stat[ids]
    lower=np.zeros(len(bits))
    multi=sizes>=2
    lower[multi]=subset_sse(sums[multi],sizes[multi])[0]
    return sums,sizes,lower,bits


def feasible_subsets(x,y,return_indices=False):
    n=len(x)
    pose=fit(x,y)
    for _ in range(8):
        q=1/(1+np.sum((pose-y)**2,axis=1))
        pose=fit(x,y,q*q)
    costs=np.zeros(n+1)
    groups=[[],[0]]
    best=score(pose,y,1.)
    for k in range(2,n+1):
        current=pose
        prev=None
        for _ in range(10):
            z=((current-y)**2).sum(axis=1)
            ids=np.sort(np.argpartition(z,k-1)[:k])
            if prev is not None and np.array_equal(prev,ids):
                break
            prev=ids
            keep=np.zeros(n)
            keep[ids]=1.
            current=fit(x,y,keep)
        groups.append(prev.tolist())
        costs[k]=((current[prev]-y[prev])**2).sum()
        best=max(best,score(current,y,1.))
    return (costs,best,groups) if return_indices else (costs,best)


def sorted_sum_candidates(A,B,first,second,limit):
    """Enumerate only pairs with independent subset SSEs below a threshold.

    B must be ordered by the second bound. Memory covers a small batch of
    viable pairs, regardless of how many cross-half combinations are skipped.
    """
    ordered=second[B]
    # searchsorted's numerical difference may round down at an equality.
    # For floating proposals widen by one ulp and retest the original sum.
    cut=limit-first[A]
    if np.issubdtype(cut.dtype,np.floating):
        cut=np.nextafter(cut,np.inf)
    lengths=np.searchsorted(ordered,cut,side='left')
    active=A[lengths>0]
    lengths=lengths[lengths>0]
    ends=np.cumsum(lengths)
    for start in range(0,int(ends[-1]) if len(ends) else 0,8192):
        ids=np.arange(start,min(start+8192,ends[-1]),dtype=np.int64)
        which=np.searchsorted(ends,ids,side='right')
        offset=ids-(ends[which]-lengths[which])
        ia,ib=active[which],B[offset]
        valid=first[ia]+second[ib]<limit
        if np.any(valid):
            yield ia[valid],ib[valid]


def full_curve(x,y,seed,return_indices=False):
    stat=point_statistics(x,y)
    split=np.array_split(np.random.default_rng(seed).permutation(len(x)),2)
    sa,ca,ea,_=half_tables(stat,split[0])
    sb,cb,eb,_=half_tables(stat,split[1])
    aa=[np.flatnonzero(ca==k) for k in range(len(split[0])+1)]
    bb=[np.flatnonzero(cb==k) for k in range(len(split[1])+1)]
    bb=[indices[np.argsort(eb[indices],kind="stable")] for indices in bb]
    start,pose,groups=feasible_subsets(x,y,True)
    curves=start.copy()
    svds=0
    for k in range(2,len(x)+1):
        best=start[k]
        for a,A in enumerate(aa):
            if not 0<=k-a<len(bb):
                continue
            B=bb[k-a]
            # A candidate full subset can be skipped when its separate block
            # minima already exceed the current certified value.
            for partA,partB in sorted_sum_candidates(A,B,ea,eb,best):
                for j in range(0,len(partA),512):
                    iA,iB=partA[j:j+512],partB[j:j+512]
                    keep=ea[iA]+eb[iB]<best
                    if np.any(keep):
                        vals=subset_sse(sa[iA[keep]]+sb[iB[keep]],k)[0]
                        svds+=len(vals)
                        index=vals.argmin()
                        if vals[index]<best:
                            best=vals[index]
                            if return_indices:
                                left_mask=iA[keep][index]
                                right_mask=iB[keep][index]
                                groups[k]=[int(v) for block,mask in zip(split,(left_mask,right_mask))
                                           for bit,v in enumerate(block) if (mask>>bit)&1]
        curves[k]=best
    result=(curves,split,svds,pose)
    return (*result,groups) if return_indices else result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('previous',type=Path)
    p.add_argument('grid',type=Path)
    p.add_argument('--all',action='store_true')
    args=p.parse_args()
    with np.load(args.grid) as z:
        coords=z['grid']
        units=int(z['units'])
        names=z['model_id']
    d=(3*units+4)//5
    with gzip.open(args.previous,'rt') as f,gzip.open(args.out,'xt',newline='') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['i','j','archive_i','archive_j','prior_open','upper','integrated_upper',
                         'trimmed_upper','best_tested_pose','examined_full_subsets','possible_subsets',
                         'seconds','curve','first_block'])
        for r in csv.DictReader(f):
            prior=min(float(v) for k,v in r.items()
                      if v and (k in ['local8','local12','split_upper'] or k.startswith('drop_')))
            if prior<.8 and not args.all:
                continue
            i,j=int(r['i']),int(r['j'])
            if names[i]!=int(r['archive_i']) or names[j]!=int(r['archive_j']):
                raise ValueError('pool ID mismatch')
            x,y=coords[i]/d,coords[j]/d
            tick=perf_counter()
            e,blocks,svds,pose=full_curve(x,y,71+i*1009+j)
            u=1-envelope_loss(e)/len(x)
            trim=1-trim_only(e)/len(x)
            bound=min(u,trim)
            if pose>bound+1e-9:
                raise ArithmeticError('attained pose exceeds upper bound')
            writer.writerow([i,j,names[i],names[j],int(prior>=.8),bound,u,trim,pose,svds,2**len(x),
                             perf_counter()-tick,' '.join(map(str,e)),' '.join(map(str,blocks[0]))])
            out.flush()


if __name__=='__main__':
    main()
