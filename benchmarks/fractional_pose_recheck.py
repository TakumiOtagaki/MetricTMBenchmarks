"""Independently re-evaluate stored poses without fitting, using the source micron grid."""
import argparse
import csv
import gzip
from contextlib import ExitStack
from itertools import chain
from math import isqrt
from pathlib import Path

import numpy as np
from numba import njit

from benchmarks.fractional_pilot import DEST
from benchmarks.fractional_quantized import scale_upper

Q=10**6
B=10**5


def pose(x,quat,trans,cells):
    """Act on each row via the conjugate quaternion vector identity."""
    a,b,c,w=map(int,quat)
    v=np.array([a,b,c],dtype=object)
    xv=x.astype(object)
    axis=v@v
    n=w*w+axis
    if n==0 or Q%cells:
        raise ValueError('invalid witness')
    # This is the active row-vector convention, equivalently R(q)^T on columns.
    cross=np.stack([b*xv[:,2]-c*xv[:,1],c*xv[:,0]-a*xv[:,2],a*xv[:,1]-b*xv[:,0]],axis=1)
    num=(w*w-axis)*xv+2*(xv@v)[:,None]*v[None,:]-2*w*cross
    center=(2*num+n)//(2*n)+np.asarray(trans,dtype=object)*(Q//cells)
    if np.max(abs(center))>5*10**8:
        raise ValueError('center outside squared-norm range')
    return np.asarray(center,dtype=np.int64)


@njit(cache=True)
def check(a,b,d):
    total=0
    for k in range(len(a)):
        p,q,r=a[k]-b[k]
        sq=p*p+q*q+r*r
        root=int(np.sqrt(sq))
        while root*root<sq:
            root+=1
        while root>0 and (root-1)*(root-1)>=sq:
            root-=1
        # Each rounded, transformed source point has error <=sqrt(3) grid
        # units; both together cost <=2*sqrt(3)<4. Upper square is (||v||+4)^2.
        total+=B*d*d//(d*d+sq+8*root+16)
    return total


def python_check(a,b,d):
    unit=10**15
    total=0
    for left,right in zip(a,b):
        sq=sum((int(x)-int(y))**2 for x,y in zip(left,right))
        n=isqrt(sq)
        total+=unit*d*d//(d*d+sq+8*(n+(n*n<sq))+16)
    return total,len(a)*unit


def run(tag,grids,dest):
    with np.load(grids/(tag+'.npz')) as z:
        x=z['fine']
    L=x.shape[1]
    d=scale_upper(L,tag=='T1284',Q)-int(tag=='T1284' or L>=30)
    if B*d*d>=2**63 or np.max(abs(x))>5*10**8:
        raise ValueError('integer range')
    posekeys='qx qy qz qw tx ty tz'.split()
    common={}
    with (dest/(tag+'_positive_frames.csv')).open() as f:
        for row in csv.DictReader(f):
            i=int(row['i'])
            if i in common:
                raise ValueError('duplicate shared frame')
            vals=[int(row[k]) for k in posekeys]
            common[i]=pose(x[i],vals[:4],vals[4:],10000)
    hits=fallback=unverified=0
    ids=set()
    minimum=1.
    missed=[]
    with ExitStack() as stack:
        files=[stack.enter_context(gzip.open(dest/(tag+'_positive_witnesses.csv.gz'),'rt'))]
        extra=dest/(tag+'_positive_boundary.csv')
        if extra.exists():
            files.append(stack.enter_context(extra.open()))
        for row in chain.from_iterable(csv.DictReader(f) for f in files):
            i,j=int(row['i']),int(row['j'])
            if not i<j or (i,j) in ids:
                raise ValueError('invalid pair')
            ids.add((i,j))
            if row['source']=='common':
                a,b=common[i],common[j]
            else:
                vals=[int(row[k]) for k in posekeys]
                a,b=pose(x[i],vals[:4],vals[4:],int(row['cells_per_A'])),x[j]
            num,den=int(check(a,b,d)),L*B
            if 5*num<4*den:
                fallback+=1
                num,den=python_check(a,b,d)
            if 5*num<4*den:
                unverified+=1
                missed.append([i,j,row['source'],num,den])
            hits+=1
            minimum=min(minimum,num/den)
    with (dest/(tag+'_positive_recheck.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target poses second_precision unsuccessful minimum_lower_score'.split())
        wr.writerow([tag,hits,fallback,unverified,minimum])
    with (dest/(tag+'_positive_recheck_open.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow('i j source numerator denominator'.split())
        wr.writerows(missed)
    print(tag,hits,'recheck open',unverified,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',choices=['R2454','T1284'])
    p.add_argument('grids',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    a=p.parse_args()
    run(a.tag,a.grids,a.output)
