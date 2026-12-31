"""Source-certified site-score intervals from anchored retained-size SSE minima."""
import argparse
import csv
import ctypes
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.anchor_envelope import membership_masks
from benchmarks.full_trimmed_audit import block_table,remap
from benchmarks.full_trimmed_curve import sorted_sum_candidates
from benchmarks.trimmed_envelope_audit import horn_from_sums
from benchmarks.trimmed_whole_audit import compact_sums,lowered_sse

UNIT=10**8


def verify_curves(x,y,inc,exc,d,seed,stored=False):
    n=len(x)
    rng=np.random.default_rng(seed)
    st=compact_sums(x,y)
    splits=[np.array_split(rng.permutation(n),2) for _ in range(3)]
    tables=[[block_table(st,part) for part in split] for split in splits]
    first=splits[0]
    (sa,xa,ea),(sb,xb,eb)=tables[0]
    ma,mb=map(membership_masks,first)
    alternate=[]
    for (u,v),((_,_,eu),(_,_,ev)) in zip(splits[1:],tables[1:]):
        alternate.append((remap(first[0],u),remap(first[1],u),remap(first[0],v),remap(first[1],v),eu,ev))
    if not stored:
        inc=np.maximum(0,np.asarray(inc)*(d*d)*(1-1e-9)).astype(np.int64)
        exc=np.maximum(0,np.asarray(exc)*(d*d)*(1-1e-9)).astype(np.int64)
    else:
        inc,exc=np.asarray(inc,dtype=np.int64),np.asarray(exc,dtype=np.int64)
        if (inc.shape!=(n,n) or exc.shape!=(n,n) or inc.min()<0 or exc.min()<0 or
                max(inc.max(),exc.max())>=2**61 or np.any(inc[:,0]) or np.any(exc[:,:2])):
            raise ValueError('invalid recorded anchored energy data')
    tests=0
    for k in range(2,n+1):
        istore=inc[:,k-1]
        estore=exc[:,k] if k<n else np.zeros(n,np.int64)
        bound=max(istore.max(),estore.max())
        for a in range(len(first[0])+1):
            b=k-a
            if not 0<=b<=len(first[1]):
                continue
            A=np.flatnonzero(sa==a)
            B=np.flatnonzero(sb==b)
            B=B[np.argsort(eb[B])]
            for ia,ib in sorted_sum_candidates(A,B,ea,eb,bound):
                masks=ma[ia]|mb[ib]
                need=np.zeros(len(masks),np.int64)
                for j in range(n):
                    need=np.maximum(need,np.where(masks&(1<<j),istore[j],estore[j]))
                valid=ea[ia]+eb[ib]<need
                for pa,pb,qa,qb,pu,pv in alternate:
                    valid&=(pu[pa[ia]|pb[ib]]+pv[qa[ia]|qb[ib]])<need
                for left,right,mask,threshold in zip(ia[valid],ib[valid],masks[valid],need[valid]):
                    sums=xa[left]+xb[right]
                    threshold=int(threshold)
                    tests+=1
                    while threshold and not horn_from_sums(sums,k,threshold):
                        if stored:
                            raise ArithmeticError('anchored subset threshold fails')
                        threshold=max(0,threshold-max(1,threshold//10**8))
                        # Updating some thresholds affects no earlier successful checks.
                        for site in range(n):
                            target=istore if (mask>>site)&1 else estore
                            target[site]=min(target[site],threshold)
    hi=[[lowered_sse(int(v),k+1) for k,v in enumerate(row)] for row in inc]
    ex=[[lowered_sse(int(v),k) for k,v in enumerate(row)] for row in exc]
    return hi,ex,tests,[inc.tolist(),exc.tolist()]


def interval_impossible(inc,exc,d2,lo,hi,bins,num=4,den=5):
    if lo:
        smax=(d2*(bins-lo)+lo-1)//lo
        e=[max(a,b-smax) for a,b in zip(exc,inc)]
    else:
        e=exc
    hull=[]
    for k in range(len(e)):
        while len(hull)>1:
            a,b=hull[-2:]
            if (e[b]-e[a])*(k-b)<=(e[k]-e[b])*(b-a):
                break
            hull.pop()
        hull.append(k)
    short=0
    for a,b in zip(hull,hull[1:]):
        delta=e[b]-e[a]
        width=b-a
        short+=UNIT*width*delta//(width*d2+delta)
    n=len(e)
    return den*((bins-hi)*UNIT+bins*short)>(den-num)*n*bins*UNIT


def recover_bounds(inc,exc,d,bins,proposed_low,proposed_high,num=4,den=5):
    n=len(inc)
    lower=[]
    upper=[]
    for site in range(n):
        l,h=int(proposed_low[site]),int(proposed_high[site])
        if not (0<=l<=bins and 0<=h<=bins):
            raise ValueError('proposed score interval outside [0,1]')
        if l<=h:
            minimum,maximum=l,h
            stack=[(0,l),(h,bins)]
        else:
            minimum,maximum=bins,0
            stack=[(0,bins)]
        while stack:
            a,b=stack.pop()
            if a==b or interval_impossible(inc[site],exc[site],d*d,a,b,bins,num,den):
                continue
            if b-a==1:
                minimum=min(minimum,a)
                maximum=max(maximum,b)
            else:
                mid=(a+b)//2
                stack.extend(((a,mid),(mid,b)))
        lower.append(minimum)
        upper.append(maximum)
    return lower,upper


def bounded_fn(path):
    fn=ctypes.CDLL(str(path.resolve())).weight_general_bounded
    grid=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    I=ctypes.c_int64
    fn.argtypes=[grid,grid,ctypes.c_int,I,ctypes.c_int,I,grid,grid,grid,I]
    fn.restype=ctypes.c_int
    return fn


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('--grid',type=Path,default=Path('/tmp/metrictm-md/R2454_300k.npz'))
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-general-bounded.so'))
    p.add_argument('--verify',action='store_true')
    p.add_argument('--cap',type=int,default=20000)
    args=p.parse_args()
    fn=bounded_fn(args.lib)
    with np.load(args.grid) as arc:
        if int(arc['units'])!=300000 or str(arc['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':
            raise ValueError('unexpected R2454 source')
        coords,names=arc['grid'],arc['model_id']
    d=180000
    with gzip.open(args.input,'rt') as f,gzip.open(args.out,'xt',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['i','j','archive_i','archive_j','bins','lo','hi','anchor_pruned','cap','cover_pruned',
                    'visited','tests','source_s','cover_s','include','exclude'])
        for r in csv.DictReader(f):
            i,j=int(r['i']),int(r['j'])
            if names[i]!=int(r['archive_i']) or names[j]!=int(r['archive_j']):
                raise ValueError('archive identity mismatch')
            rawinc,rawexc=json.loads(r['include']),json.loads(r['exclude'])
            tick=perf_counter()
            inc,exc,tests,saved=verify_curves(coords[i],coords[j],rawinc,rawexc,d,71+i*1009+j,args.verify)
            bins=int(r['bins'])
            lo,hi=recover_bounds(inc,exc,d,bins,r['lo'].split(),r['hi'].split())
            ready=perf_counter()
            eliminated=any(a>b for a,b in zip(lo,hi))
            counts=np.zeros(6,np.int64)
            cap=int(r['cap']) if args.verify else args.cap
            hard=0
            if not eliminated:
                hard=fn(coords[i],coords[j],len(lo),d,1,cap,counts,np.array(lo,np.int64),np.array(hi,np.int64),bins)
                if hard<0:
                    raise ValueError('invalid candidate interval')
            if args.verify and (int(r['anchor_pruned']),int(r['cover_pruned']))!=(int(eliminated),hard):
                raise ArithmeticError('conditional source replay mismatch')
            w.writerow([i,j,names[i],names[j],bins,' '.join(map(str,lo)),' '.join(map(str,hi)),int(eliminated),
                        cap,hard,counts[0],tests,ready-tick,perf_counter()-ready,
                        '' if args.verify else json.dumps(saved[0],separators=(',',':')),
                        '' if args.verify else json.dumps(saved[1],separators=(',',':'))])
            out.flush()


if __name__=='__main__':
    main()
