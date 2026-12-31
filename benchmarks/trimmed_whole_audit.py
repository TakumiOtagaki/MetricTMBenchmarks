"""Source-integer verification of R2454 split and near-full trimmed-SSE bounds."""
import argparse
import csv
import gzip
import json
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_audit import UNIT
from benchmarks.trimmed_envelope import local_bounds,point_statistics
from benchmarks.trimmed_envelope_audit import (
    WEIGHT_UNIT,enclose,horn_from_sums,integer_energy,integer_group_loss,integer_statistics,
)
from benchmarks.trimmed_whole import drop_indices,retained_minimum


def lowered_sse(threshold,k):
    extra=isqrt(3*k)
    extra+=extra*extra!=3*k
    return max(0,isqrt(threshold)-extra)**2


def convolution(a,b):
    return [min(a[j]+b[k-j] for j in range(max(0,k-len(b)+1),min(k,len(a)-1)+1))
            for k in range(len(a)+len(b)-1)]


def compact_sums(x,y):
    # Integer statistics are constructed with Python integers. The optional
    # narrow copy is used only when every possible absolute partial sum fits.
    stats=integer_statistics(x,y)
    if max(abs(stats).sum(axis=0))<np.iinfo(np.int64).max//2:
        stats=np.array(stats,dtype=np.int64)
    return stats


def omitted_proof(stats,drop,threshold,allow_lowering):
    n=len(stats)
    total=stats.sum(axis=0)
    ix=drop_indices(n,drop)
    for start in range(0,len(ix),128):
        sums=total-stats[ix[start:start+128]].sum(axis=1)
        for row in sums:
            while threshold and not horn_from_sums(row,n-drop,threshold):
                if not allow_lowering:
                    raise ArithmeticError('declared near-full subset threshold fails')
                threshold=max(0,threshold-max(1,threshold//10**8))
    return threshold


def exact_split(x,y,dhi,seed,partitions):
    rng=np.random.default_rng(seed)
    n=len(x)
    best=[0]*(n+1)
    saved=[]
    for _ in range(partitions):
        blockproof=[]
        cur=[0]
        for ids in np.array_split(rng.permutation(n),(n+10)//11):
            energy,den,thresholds=integer_energy(x[ids],y[ids],dhi,True)
            cur=convolution(cur,energy)
            blockproof.append([ids.tolist(),thresholds])
        saved.append(blockproof)
        best=list(map(max,best,cur))
    return best,saved


def exact_one(x,y,dhi,i,j,row):
    n=len(x)
    seed=71+i*1009+j
    for size in [12,8]:
        if float(row[f'local{size}'])>=.8:
            continue
        g,w=local_bounds(x.astype(float),y.astype(float),float(dhi),size,4,seed,
                         return_witness=True,sparse=True)
        num,den,terms=enclose(x,y,dhi,g,w,True)
        if 5*num<4*den:
            payload=[[list(map(int,v)),q,c,h] for v,q,c,h in terms]
            return num,den,f'local{size}',payload
    curve,proof=exact_split(x,y,dhi,seed,4)
    den=n*UNIT
    value=den-integer_group_loss(curve,dhi*dhi)
    if 5*value<4*den:
        return value,den,'split',[proof,[]]
    full=[]
    stats=compact_sums(x,y)
    floats=point_statistics(x/dhi,y/dhi)
    for drop in range(max(0,int(row['last_drop']))+1):
        k=n-drop
        approx=retained_minimum(floats,drop)*dhi*dhi
        proposed=max(0,int(approx))
        threshold=omitted_proof(stats,drop,proposed,True)
        full.append(threshold)
        val=lowered_sse(threshold,k)
        for h in range(k,n+1):
            curve[h]=max(curve[h],h*val//k)
        value=den-integer_group_loss(curve,dhi*dhi)
        if 5*value<4*den:
            return value,den,f'drop{drop}',[proof,full]
    return value,den,'open',[proof,full]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('floating',type=Path)
    p.add_argument('grid',type=Path)
    args=p.parse_args()
    with np.load(args.grid) as z:
        coords=z['grid']
        ids=z['model_id']
        dhi=(3*int(z['units'])+4)//5
    with gzip.open(args.floating,'rt') as f,gzip.open(args.out,'xt',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['i','j','archive_i','archive_j','stage','numerator','denominator',
                    'strictly_below','seconds','proof'])
        for row in csv.DictReader(f):
            vals=[float(v) for k,v in row.items()
                  if v and (k in ('local8','local12','split_upper') or k.startswith('drop_'))]
            if min(vals)>=.8:
                continue
            i,j=int(row['i']),int(row['j'])
            if ids[i]!=int(row['archive_i']) or ids[j]!=int(row['archive_j']):
                raise ValueError('wrong archive indices')
            tick=perf_counter()
            num,den,stage,data=exact_one(coords[i],coords[j],dhi,i,j,row)
            w.writerow([i,j,ids[i],ids[j],stage,num,den,int(5*num<4*den),perf_counter()-tick,
                        json.dumps(data,separators=(',',':'))])
            out.flush()


if __name__=='__main__':
    main()
