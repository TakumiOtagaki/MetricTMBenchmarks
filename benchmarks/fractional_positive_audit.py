"""Verify all feasible pose hits in a 1,000-model external pool on original-coordinate grids."""
import argparse
import csv
import gzip
import hashlib
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from benchmarks.fractional_external import EXPECTED
from benchmarks.fractional_pilot import DEST
from benchmarks.fractional_quantized import GRID,UNIT,floor_root,scale_upper
from benchmarks.test_split import SEED,fit,index,matching,rna_scale,sites

QUAT=32768
FINE=10**6
FINE_UNIT=10**12
TAU=.8


def fit_rt(x,y,w):
    w=w/w.sum(axis=1,keepdims=True)
    cx=(x*w).sum(axis=1,keepdims=True)
    cy=(y*w).sum(axis=1,keepdims=True)
    u,_,vt=np.linalg.svd(((x-cx)*w).transpose(0,2,1)@(y-cy))
    u[:,:,-1]*=np.where(np.linalg.det(u@vt)<0,-1.,1.)[:,None]
    rot=u@vt
    return rot,(cy-cx@rot)[:,0,:],(x-cx)@rot+cy


def best_fit(x,y,d,return_count=False):
    n,L,_=x.shape
    rot,trans,z=fit_rt(x,y,np.ones((1,L,1)))
    vals=sites(z,y,d)
    best=vals.mean(axis=1)
    active=np.flatnonzero(best<TAU)
    calls=len(active)
    vals=vals[active]
    for _ in range(10):
        if not len(active):
            break
        r,t,z=fit_rt(x[active],y[active],vals[:,:,None]**2)
        vals=sites(z,y[active],d)
        score=vals.mean(axis=1)
        better=score>best[active]
        keep=score>best[active]+1e-10
        rot[active[better]]=r[better]
        trans[active[better]]=t[better]
        best[active]=np.maximum(best[active],score)
        active,vals=active[keep],vals[keep]
    return (best,rot,trans,calls) if return_count else (best,rot,trans)


def quantize(rot,trans,cells,qscale):
    q=np.rint(Rotation.from_matrix(rot).as_quat()*qscale).astype(np.int64)
    t=np.rint(trans*cells).astype(np.int64)
    return q,t


@njit(cache=True)
def placed(points,q,t):
    a,b,c,w=q
    norm=a*a+b*b+c*c+w*w
    if norm==0:
        raise ValueError('zero quaternion')
    # Row vector convention matches sites(x @ R + t,y,d).
    r=np.empty((3,3),dtype=np.int64)
    r[0]=np.array([norm-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)])
    r[1]=np.array([2*(a*b+c*w),norm-2*(a*a+c*c),2*(b*c-a*w)])
    r[2]=np.array([2*(a*c-b*w),2*(b*c+a*w),norm-2*(a*a+b*b)])
    result=np.empty_like(points)
    for h in range(len(points)):
        for k in range(3):
            v=points[h,0]*r[0,k]+points[h,1]*r[1,k]+points[h,2]*r[2,k]
            result[h,k]=(2*v+norm)//(2*norm)+t[k]
    return result


@njit(cache=True)
def lower_num(a,b,d):
    # Each placed model lies within sqrt(3) grid units of its integer points.
    # Two such uncertainties plus floor-to-ceil distance error fit in 5 units.
    total=0
    for k in range(len(a)):
        x,y,z=a[k]-b[k]
        radius=floor_root(x*x+y*y+z*z)+5
        total+=UNIT*d*d//(d*d+radius*radius)
    return total


def fine_witness(x,y,rot,trans,d):
    qs,ts=quantize(rot,trans,FINE,10**8)
    a,b,c,w=map(int,qs)
    norm=a*a+b*b+c*c+w*w
    mat=np.array([[norm-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                  [2*(a*b+c*w),norm-2*(a*a+c*c),2*(b*c-a*w)],
                  [2*(a*c-b*w),2*(b*c+a*w),norm-2*(a*a+b*b)]],dtype=object)
    residual=x.astype(object)@mat+(ts.astype(object)-y.astype(object))*norm
    total=0
    for row in residual:
        # The exact rational motion is applied to the source grid without
        # rounding its image. Two uncertain endpoints cost <=sqrt(3) units.
        hi=isqrt(sum(int(v)**2 for v in row))//norm+3
        total+=FINE_UNIT*d*d//(d*d+hi*hi)
    return total,len(x)*FINE_UNIT,qs,ts


def d_lower(L,protein,cells):
    hi=scale_upper(L,protein,cells)
    return hi-1 if protein or L>=30 else hi


def run(source,grids,dest):
    tag=source.stem
    with np.load(source) as z:
        raw=z['coords']
    x=raw[np.sort(np.random.default_rng(SEED).permutation(len(raw))[:1000])]
    with np.load(grids/(tag+'.npz')) as z:
        coarse,fine=z['coarse'],z['fine']
    n,L,_=x.shape
    if np.max(abs(coarse))>500*GRID:
        raise ValueError('coordinate arithmetic range')
    protein=tag=='T1284'
    d=max(.5,1.24*np.cbrt(L-15)-1.8) if protein else rna_scale(L)
    dlo=d_lower(L,protein,GRID)
    dfine=d_lower(L,protein,FINE)
    rng=np.random.default_rng(SEED)
    pivot=rng.integers(n)
    start=perf_counter()
    rot,trans,pose=fit_rt(x,x[pivot:pivot+1],np.ones((1,L,1)))
    quats,translations=quantize(rot,trans,GRID,QUAT)
    if np.max(abs(translations))>20_000_000:
        raise ValueError('translation outside verified bound')
    common=np.stack([placed(p,q,t) for p,q,t in zip(coarse,quats,translations)])
    with (dest/(tag+'_positive_frames.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow('i qx qy qz qw tx ty tz'.split())
        wr.writerows([k,*q,*t] for k,(q,t) in enumerate(zip(quats,translations)))
    _,feat=index(x,SEED)
    i,j=np.triu_indices(n,1)
    candidates=np.zeros(len(i),dtype=bool)
    certified=candidates.copy()
    with gzip.open(dest/(tag+'_positive_witnesses.csv.gz'),'wt') as f:
        wr=csv.writer(f)
        wr.writerow('i j source numerator denominator cells_per_A qx qy qz qw tx ty tz'.split())
        for first in range(0,len(i),512):
            ids=np.arange(first,min(first+512,len(i)))
            seen=sites(pose[i[ids]],pose[j[ids]],d).mean(axis=1)>=TAU
            for p in ids[seen]:
                a,b=i[p],j[p]
                num=int(lower_num(common[a],common[b],dlo))
                den=L*UNIT
                candidates[p]=True
                if 5*num>=4*den:
                    certified[p]=True
                    wr.writerow([a,b,'common',num,den,GRID,*(['']*7)])
                else:
                    r=rot[a]@rot[b].T
                    t=(trans[a]-trans[b])@rot[b].T
                    num,den,q,t=fine_witness(fine[a],fine[b],r,t,dfine)
                    if 5*num>=4*den:
                        certified[p]=True
                        wr.writerow([a,b,'fine_common',num,den,FINE,*q,*t])
            ids=ids[~seen | ~certified[ids]]
            if len(ids):
                ids=ids[matching(feat,i[ids],j[ids],d,L)>=TAU]
            if not len(ids):
                continue
            vals,r,t=best_fit(x[i[ids]],x[j[ids]],d)
            for k in np.flatnonzero(vals>=TAU):
                p=ids[k]
                a,b=i[p],j[p]
                candidates[p]=True
                q,z=quantize(r[k],t[k],GRID,QUAT)
                if np.max(abs(z))>20_000_000:
                    raise ValueError('translation outside verified bound')
                posed=placed(coarse[a],q,z)
                num,den=int(lower_num(posed,coarse[b],dlo)),L*UNIT
                if 5*num>=4*den:
                    certified[p]=True
                    wr.writerow([a,b,'pair',num,den,GRID,*q,*z])
                else:
                    num,den,q,z=fine_witness(fine[a],fine[b],r[k],t[k],dfine)
                    if 5*num>=4*den:
                        certified[p]=True
                        wr.writerow([a,b,'fine_pair',num,den,FINE,*q,*z])
    elapsed=perf_counter()-start
    missing=np.flatnonzero(candidates&~certified)
    if np.count_nonzero(candidates)!=EXPECTED[tag][0]:
        raise ValueError('baseline feasible hit count changed')
    with (dest/(tag+'_positive_audit.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target population candidate_poses certified_positive uncertified seconds candidate_sha256 certified_sha256'.split())
        wr.writerow([tag,len(i),int(candidates.sum()),int(certified.sum()),len(missing),elapsed,
                     hashlib.sha256(candidates.tobytes()).hexdigest(),hashlib.sha256(certified.tobytes()).hexdigest()])
    with (dest/(tag+'_positive_open.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow(['i','j'])
        wr.writerows(zip(i[missing],j[missing]))
    print(tag,'certified',certified.sum(),'of',candidates.sum(),'positive poses',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('grids',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    args=p.parse_args()
    run(args.source,args.grids,args.output)
