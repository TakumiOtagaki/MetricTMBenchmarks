"""Compare fixed first matches and alternating matches on observed RNA traces."""
import csv
import ctypes as ct
from fractions import Fraction
import hashlib
from itertools import combinations, product
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from time import process_time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from benchmarks.md_common_quartet import matrix

PIVOT = '1ehz_A'
D = 2.7
UNIT = 10**10
RAW = {}
POOL = {}


def init(lib):
    global dp
    dp = ct.CDLL(str(lib.resolve())).ordered
    dp.argtypes = [ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    dp.restype = ct.c_int


def match(q, ordered):
    if not ordered:
        return linear_sum_assignment(q, maximize=True)
    a,b = np.empty((2,min(q.shape)),dtype=np.int32)
    assert q.flags.c_contiguous and q.dtype == np.float64
    n = dp(q.ctypes.data,*q.shape,a.ctypes.data,b.ctypes.data)
    return a[:n][::-1],b[:n][::-1]


def fit(x,y,w):
    w=w/w.sum()
    a,b=w@x,w@y
    u,_,v=np.linalg.svd(((x-a)*w[:,None]).T@(y-b))
    if np.linalg.det(u@v)<0:
        u[:,-1]*=-1
    r=u@v
    return r,b-a@r


def axes(x):
    c=x.mean(0)
    v=np.linalg.eigh((x-c).T@(x-c))[1]
    if np.linalg.det(v)<0:
        v[:,0]*=-1
    return c,v


def rational(key):
    # Exact integer grid for the observed decimals, without float conversion.
    if key not in GRIDS:
        grid=[[Fraction(z)*10**30 for z in row] for row in RAW[key]]
        assert all(x.denominator==1 for row in grid for x in row)
        GRIDS[key]=np.asarray([[int(x) for x in row] for row in grid],dtype=object)
    return GRIDS[key]


GRIDS={}


def verify(x,y,pose,ordered):
    a,b,r,t=pose
    assert len(set(a))==len(a)==len(set(b))
    if ordered:
        assert np.all(np.diff(a)>0) and np.all(np.diff(b)>0)
    quat=tuple(map(int,np.rint(Rotation.from_matrix(r).as_quat()*UNIT)))
    trans=np.rint(t*UNIT).astype(np.int64).astype(object)
    den,mat=matrix(quat)
    diff=(x[a]@mat-den*y[b])+den*trans*(10**30//UNIT)
    d2=(27*den*10**29)**2
    ticks=sum((UNIT*d2)//(d2+v) for v in (diff**2).sum(1))//max(len(x),len(y))
    return ticks


def search(x,y,ordered):
    c,u=axes(x)
    e,v=axes(y)
    n=max(len(x),len(y))
    initial=frozen=best=-1.
    for h,k in product((-1,1),repeat=2):
        r=(u*[h,k,h*k])@v.T
        t=e-c@r
        q=1/(1+cdist(x@r+t,y,'sqeuclidean')/D**2)
        a,b=match(q,ordered)
        first=q[a,b]
        initial=max(initial,first.sum()/n)
        xx,yy=x[a],y[b]
        fixed=first
        for _ in range(10):
            rf,tf=fit(xx,yy,fixed**2)
            fixed=1/(1+np.sum((xx@rf+tf-yy)**2,axis=1)/D**2)
        frozen=max(frozen,fixed.sum()/n)
        prev=first.sum()
        for step in range(10):
            r,t=fit(x[a],y[b],q[a,b]**2)
            q=1/(1+cdist(x@r+t,y,'sqeuclidean')/D**2)
            middle=q[a,b].sum()
            a,b=match(q,ordered)
            score=q[a,b].sum()
            assert prev<=middle+1e-8 and middle<=score+1e-8
            prev=score
        if prev/n>best:
            best=prev/n
            pose=(a,b,r,t)
    return initial,frozen,best,pose


def compare(pair):
    i,j=pair
    fields=[]
    for order in (True,False):
        start=process_time()
        initial,frozen,best,pose=search(POOL[i],POOL[j],order)
        elapsed=process_time()-start
        ticks=verify(rational(i),rational(j),pose,order)
        assert abs(ticks/UNIT-best)<1e-6
        fields.extend([initial,frozen,best,ticks,elapsed])
    return [i,j,len(POOL[i]),len(POOL[j]),*fields]


def main(source,lib,out):
    init(lib)
    out.mkdir(exist_ok=True,parents=True)
    lengths={}
    with source.open() as stream:
        for line in stream:
            key,xyz=json.loads(line)
            assert key not in lengths
            lengths[key]=len(xyz)
            if min(len(xyz),76)*5>=3*max(len(xyz),76):
                RAW[key]=xyz
                POOL[key]=np.asarray(xyz,dtype=float)
    assert len(lengths)==15441 and lengths[PIVOT]==76
    with (out/'lengths.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['chain','observed'])
        w.writerows(sorted(lengths.items()))
    chosen={PIVOT[:4]:PIVOT}
    for key in sorted(POOL,key=lambda k:hashlib.sha256(k.encode()).digest()):
        if 70<=len(POOL[key])<=82:
            chosen.setdefault(key[:4],key)
        if len(chosen)==96:
            break
    assert len(chosen)==96
    (out/'panel.txt').write_text(''.join(k+'\n' for k in chosen.values()))
    keys=[(PIVOT,k) for k in sorted(POOL) if k!=PIVOT]
    keys+=list(combinations(list(chosen.values())[1:],2))
    print(len(POOL),len(keys),flush=True)
    with get_context('fork').Pool(6) as workers, (out/'scores.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['x','y','m','n']+[p+'_'+k for p in ('ordered','free')
                    for k in ('initial','frozen','final','ticks','cpu')])
        for i,r in enumerate(workers.imap(compare,keys,chunksize=8)):
            w.writerow(r)
            if i%1000==0:
                f.flush()
                print(i,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
