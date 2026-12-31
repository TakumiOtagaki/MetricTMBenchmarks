"""Verify additional hits at 0.8 using the original decimals and rational motions."""
import csv
from fractions import Fraction
import gzip
from math import isqrt
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from benchmarks.align_search import init, fit, match
from benchmarks.md_common_quartet import matrix
from benchmarks.test_split import rna_scale

U=10**12


def grid(row):
    converted=[[Fraction(str(z))*U for z in xyz] for xyz in row]
    assert all(z.denominator==1 for xyz in converted for z in xyz)
    return np.asarray([[int(z) for z in xyz] for xyz in converted],dtype=object)


def verify(n,x,y,a,b,quat,t):
    assert len(a)==len(b)==len(set(a))==len(set(b)) and len(a)>0
    assert min(min(a),min(b))>=0 and max(max(a),max(b))<n
    den,mat=matrix(quat)
    assert den>0
    diff=x[a]@mat+den*(np.asarray(t,dtype=object)-y[b])
    if n>=30:
        d=isqrt((2*n-1)*18*U*U//100)-5*U//2
    else:
        d=next(v for l,v in [(11,3),(15,4),(19,5),(23,6),(29,7)] if n<=l)*U//10
    d2=(den*d)**2
    return sum(U*d2//(d2+s) for s in (diff**2).sum(1))//n


def witness(x,y,ordered):
    n=len(x)
    d=rna_scale(n)
    r,t=fit(x,y,np.ones(n))
    for step in range(11):
        q=1/(1+cdist(x@r+t,y,'sqeuclidean')/d**2)
        a,b=match(q,ordered)
        if step<10:
            r,t=fit(x[a],y[b],q[a,b]**2)
    quat=list(map(int,np.rint(Rotation.from_matrix(r).as_quat()*U)))
    trans=list(map(int,np.rint(t*U)))
    return a,b,quat,trans


def run(cache,out,lib):
    init(lib)
    last=None
    with gzip.open(out/'hits.csv.gz','rt') as stream,gzip.open(out/'extra.csv.gz','wt') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target i j rule ticks qx qy qz qw tx ty tz sites'.split())
        for row in csv.DictReader(stream):
            if row['fixed']=='3' or max(row['ordered'],row['free'])!='3':
                continue
            tag=row['target']
            if last!=tag:
                xyz=np.load(cache/(tag+'.npy'))
                with np.load(cache/(tag+'.npz')) as z:
                    decimal=z['decimal']
                last=tag
                grids={}
            i,j=int(row['i']),int(row['j'])
            for k in (i,j):
                if k not in grids:
                    grids[k]=grid(decimal[k])
            for rule in ['ordered','free']:
                if row[rule]!='3':
                    continue
                a,b,q,t=witness(xyz[i],xyz[j],rule=='ordered')
                if rule=='ordered':
                    assert (np.diff(a)>0).all() and (np.diff(b)>0).all()
                ticks=verify(len(xyz[i]),grids[i],grids[j],a,b,q,t)
                assert ticks>=4*U//5,(tag,i,j,rule,ticks)
                w.writerow([tag,i,j,rule,ticks,*q,*t,' '.join(f'{u}-{v}' for u,v in zip(a,b))])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
