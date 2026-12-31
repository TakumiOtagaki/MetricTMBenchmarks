"""Exact lower bound on weighted rigid least squares for use in local TM bounds."""
from itertools import permutations
from math import isqrt

import numpy as np

WEIGHT_SCALE=1024


def determinant(a):
    n=len(a)
    total=0
    for perm in permutations(range(n)):
        sign=(-1)**sum(perm[i]>perm[j] for i in range(n) for j in range(i+1,n))
        term=sign
        for i,j in enumerate(perm):
            term*=int(a[i,j])
        total+=term
    return total


def weighted_floor(x,y,w):
    """Lower bound for original sites within sqrt(3)/2 of each grid point."""
    x,y,w=[np.asarray(a,dtype=object) for a in (x,y,w)]
    W=int(w.sum())
    if W==0:
        return 0
    sx,sy=w@x,w@y
    sq=W*sum(w[i]*(x[i]@x[i]+y[i]@y[i]) for i in range(len(w)))-sx@sx-sy@sy
    h=W*(x.T@(w[:,None]*y))-np.outer(sx,sy)
    trace=h.trace()
    z=np.array([h[1,2]-h[2,1],h[2,0]-h[0,2],h[0,1]-h[1,0]],dtype=object)
    q=np.empty((4,4),dtype=object)
    q[0,0]=trace
    q[1:,0]=q[0,1:]=z
    q[1:,1:]=h+h.T-np.eye(3,dtype=object)*trace
    # Only the subsequent integer positive-definiteness test certifies the bound.
    lam=int(np.linalg.eigvalsh(np.asarray(q,dtype=float))[-1])+1
    step=1
    while True:
        shift=lam*np.eye(4,dtype=object)-q
        if all(determinant(shift[:k,:k])>0 for k in range(1,5)):
            break
        lam+=step
        step*=2
    lower=max(0,int(sq-2*lam)//W)
    # In weighted product norm, rounding the two collections changes the
    # residual vector length by at most sqrt(3 W), uniformly over all poses.
    return max(0,isqrt(lower)-isqrt(3*W)-1)**2
