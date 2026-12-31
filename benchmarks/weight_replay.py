"""Independent Python proof on GCAA using direct weighted quaternion matrices."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_trimmed import positive_definite

Q=8192


def weighted_pd(x,y,lo,hi):
    n=len(x)
    weights=[5*a*b for a,b in zip(lo,hi)]
    intercept=sum((Q-a)*(Q-b) for a,b in zip(lo,hi))
    cutoff=300**2*(n*Q**2-5*intercept)
    if cutoff<0:
        return True
    W=sum(weights)
    if not W:
        return False
    # Compute the centered quaternion quadratic directly from the two traces.
    w=np.array(weights,dtype=object)
    cx=w@x;cy=w@y
    e=(W*(w@((x*x+y*y).sum(axis=1)))-cx@cx-cy@cy)
    cross=W*(x.T@(w[:,None]*y))-np.outer(cx,cy)
    tr=cross.trace()
    q=np.zeros((4,4),dtype=object)
    q[0,0]=tr
    q[0,1:]=q[1:,0]=[cross[1,2]-cross[2,1],cross[2,0]-cross[0,2],cross[0,1]-cross[1,0]]
    q[1:,1:]=cross+cross.T-np.eye(3,dtype=object)*tr
    return positive_definite((e-W*cutoff)*np.eye(4,dtype=object)-2*q)


def replay(x,y,cap=50000):
    x,y=np.asarray(x,dtype=object),np.asarray(y,dtype=object)
    n=len(x)
    stack=[([0 if j==first else Q//5 for j in range(n)],[Q]*n,first) for first in range(n)]
    visited=0
    while stack and visited<cap:
        lo,hi,anchor=stack.pop()
        visited+=1
        hi[anchor]=min(hi)
        lo=[max(v,lo[anchor]) for v in lo]
        total=sum(hi)
        if 5*total<4*n*Q:
            continue
        lo=[max(a,4*n*Q//5-total+b) for a,b in zip(lo,hi)]
        if any(a>b for a,b in zip(lo,hi)):
            continue
        if weighted_pd(x,y,lo,hi):
            continue
        # Different split order and midpoint from the native code.
        j=max(range(n),key=lambda i:hi[i]-lo[i])
        if hi[j]-lo[j]<2:
            return False,visited
        mid=(hi[j]+lo[j])//2
        high_left=hi.copy()
        high_left[j]=mid
        low_right=lo.copy()
        low_right[j]=mid
        stack.extend(((low_right,hi,anchor),(lo,high_left,anchor)))
    return not stack,visited


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('roster',type=Path)
    p.add_argument('--grid',type=Path,default=Path('/tmp/metrictm-md/gcaa-packed.npz'))
    p.add_argument('--expected',type=int,choices=[0,1],default=1)
    p.add_argument('--cap',type=int,default=50000)
    args=p.parse_args()
    with np.load(args.grid) as z:
        x=z['xyz_milli']
    if hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()!='9aee71b99201d242a7688dc015f34c646883254f5c79910c78d988193815203d':
        raise ValueError('source coordinate digest mismatch')
    with args.roster.open() as src,gzip.open(args.out,'xt',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['i','j','rejected','nodes','seconds'])
        for row in csv.DictReader(src):
            i,j=int(row['frame1']),int(row['frame2'])
            tick=perf_counter()
            neg,nodes=replay(x[i],x[j],args.cap)
            if int(neg)!=args.expected:
                raise ArithmeticError(f'outcome mismatch on {i},{j}')
            w.writerow([i,j,int(neg),nodes,perf_counter()-tick])
            out.flush()


if __name__=='__main__':
    main()
