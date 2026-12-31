"""Conservative integer edge lower bounds for replay of full-batch cascades."""
from math import isqrt

import numpy as np
from numba import njit

# Each lower bound is an integer number of 1/10^7 score units. The 10^-4-A
# coordinate grid keeps every intermediate in signed int64 within the tested
# range. Uncertain decisions are replayed with Python integers on the finer grid.
GRID = 10000
UNIT = 10**7


@njit(cache=True)
def floor_root(n):
    root=int(np.sqrt(n))
    while (root+1)*(root+1)<=n:
        root+=1
    while root*root>n:
        root-=1
    return root


@njit(cache=True)
def pair_lengths(x):
    n,L,_=x.shape
    dst=np.empty((n,L*(L-1)//2),dtype=np.int64)
    for k in range(n):
        h=0
        for i in range(L-1):
            for j in range(i+1,L):
                u=x[k,i,0]-x[k,j,0]
                v=x[k,i,1]-x[k,j,1]
                w=x[k,i,2]-x[k,j,2]
                dst[k,h]=floor_root(u*u+v*v+w*w)
                h+=1
    return dst


def scale_upper(L,protein,grid):
    if protein:
        lo,hi=0,20*grid
        limit=(124*grid)**3*(L-15)
        while lo+1<hi:
            mid=(lo+hi)//2
            if (100*mid+180*grid)**3 < limit:
                lo=mid
            else:
                hi=mid
        return max(grid//2,hi)
    for cut,k in [(11,3),(15,4),(19,5),(23,6),(29,7)]:
        if L<=cut:
            return k*(grid//10)
    return isqrt(9*grid*grid*(2*L-1)//50)+1-5*grid//2


@njit(cache=True)
def bound(g,d):
    if g<=0:
        return 0
    if 3*g*g<=4*d*d:
        return 2*UNIT*g*g//(4*d*d+g*g)
    t=g*g+4*d*d
    p=floor_root(t)
    return UNIT*(3*g-p-int(p*p<t))//(2*g)


@njit(cache=True)
def greedy_sums(feat,grid,ii,jj,off,v,flat,qscale):
    L=len(off)-1
    sums=np.zeros(len(ii),dtype=np.int64)
    for h in range(len(ii)):
        i,j=ii[h],jj[h]
        free=np.ones(L,dtype=np.bool_)
        for u in range(L):
            if not free[u]:
                continue
            best=0.
            winner=-1
            for k in range(off[u],off[u+1]):
                diff=abs(feat[i,flat[k]]-feat[j,flat[k]])
                if free[v[k]] and diff>best:
                    winner=k
                    best=diff
            if winner>=0:
                free[v[winner]]=False
                loc=flat[winner]
                g=abs(grid[i,loc]-grid[j,loc])-5
                sums[h]+=2*bound(g,qscale)
            if 5*sums[h]>2*L*UNIT:
                break
    return sums


@njit(cache=True)
def assignment_sum(grid,i,j,L,rows,cols,allowed,qscale):
    value=0
    for k in range(len(rows)):
        u,v=min(rows[k],cols[k]),max(rows[k],cols[k])
        if u<v:
            edge=L*u-u*(u+1)//2+v-u-1
            if allowed[edge]:
                g=abs(grid[i,edge]-grid[j,edge])-5
                value+=bound(g,qscale)
    return value
