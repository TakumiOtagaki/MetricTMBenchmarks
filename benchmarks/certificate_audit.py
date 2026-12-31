"""Integer enclosures on CIF decimal coordinates for a threshold boundary audit."""
import csv
import gzip
from collections import defaultdict
from math import isqrt
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import metrictm as tm
from benchmarks.test_split import OUT, SEED, rna_scale

Q = 10_000
B = 1_000_000


def scale_interval(length):
    if length<30:
        exact = next(v for n,v in [(11,3000),(15,4000),(19,5000),(23,6000),(29,7000)] if length<=n)
        return exact,exact
    a = isqrt(18_000_000*(2*length-1))-25000
    return a,a+1


def int_length(v):
    return isqrt(sum(int(k)**2 for k in v))


def upper_bound(x,y,edges,dhi):
    best = 0
    for matching in edges:
        total = 0
        for a,b in matching:
            # One unit of floor error, plus four units of site quantization.
            gap = max(0,abs(int_length(x[a]-x[b])-int_length(y[a]-y[b]))-5)
            s,d = gap,dhi
            if 3*s*s<=4*d*d:
                num,den = 2*s*s,4*d*d+s*s
            else:
                pn = 2*d*d
                pd = s*s+2*d*d+s*isqrt(s*s+4*d*d)
                num,den = pd-2*pn,pd-pn
            total += B*num//den
        best = max(best,total)
    return len(x)*B-best


def transform(x,z):
    a,b = x-x.mean(axis=0),z-z.mean(axis=0)
    u,_,vt = np.linalg.svd(a.T @ b)
    u[:,-1] *= np.sign(np.linalg.det(u@vt))
    rot = u@vt
    return rot,z.mean(axis=0)-x.mean(axis=0)@rot


def lower_bound(x,y,rot,trans,dlo):
    a,b,c,w = map(int,np.rint(Rotation.from_matrix(rot).as_quat()*B))
    norm = a*a+b*b+c*c+w*w
    mat = np.array([[norm-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                    [2*(a*b+c*w),norm-2*(a*a+c*c),2*(b*c-a*w)],
                    [2*(a*c-b*w),2*(b*c+a*w),norm-2*(a*a+b*b)]],dtype=object)
    t = np.rint(trans*Q).astype(np.int64).astype(object)
    residual = x.astype(object)@mat + (t-y.astype(object))*norm
    total = 0
    for row in residual:
        # Strictly above the rational residual norm; add site perturbations.
        radius = int_length(row)//norm + 3
        total += B*dlo*dlo//(dlo*dlo+radius*radius)
    return total,(a,b,c,w),tuple(map(int,t))


def audit(cache):
    groups, scores = defaultdict(list),defaultdict(list)
    for r in csv.DictReader((OUT/'manifest.csv').open()):
        if r['status']=='ok':
            groups[r['target']].append(r)
    with gzip.open(OUT/'pairs.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['scale']=='rna':
                scores[r['target']].append(r)
    with gzip.open(OUT/'usalign_pairs.csv.gz','rt') as external:
        us = {(r['target'], int(r['i']), int(r['j'])):float(r['usalign'])
              for r in csv.DictReader(external)}
    with (OUT/'exact_audit.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow('target i j role lower_num upper_num denominator numerical integer qx qy qz qw tx ty tz'.split())
        for t,rows in groups.items():
            length = int(rows[0]['length'])
            rng = np.random.default_rng(SEED+int(t,36))
            pivot = rng.integers(len(rows))
            edges = [rng.permutation(length)[:length//2*2].reshape(-1,2) for _ in range(8)]
            fs = lambda r: max(float(r['refined']),float(r['common']))
            choices = {}
            for side in ('below','above'):
                for name,get in [('lower',fs),('upper',lambda r:float(r['match']))]:
                    cand = [r for r in scores[t] if (get(r)>=.8)==(side=='above')]
                    if cand:
                        best = min(cand,key=lambda r:abs(get(r)-.8))
                        choices[int(best['i']),int(best['j'])] = name+'_'+side
            r = scores[t][rng.integers(len(scores[t]))]
            choices.setdefault((int(r['i']),int(r['j'])),'random')
            by_pair = {(int(r['i']),int(r['j'])):r for r in scores[t]}
            for (i,j),item in by_pair.items():
                if fs(item)>=.8 and us[t,i,j]<.8:
                    choices[i,j] = 'USalign_disagreement+' + choices.get((i,j),'extra')
            load = lambda i,suffix: np.load(cache/(rows[i]['sha256']+suffix))
            p = load(pivot,'.npy')
            for (i,j),role in choices.items():
                x,y = load(i,'.npy'),load(j,'.npy')
                gx,gy = load(i,'.grid.npy'),load(j,'.grid.npy')
                low_d,high_d = scale_interval(length)
                hi = upper_bound(gx,gy,edges,high_d)
                rx,tx = transform(x,tm.fit(x,p))
                ry,ty = transform(y,tm.fit(y,p))
                witness = lower_bound(gx,gy,rx@ry.T,(tx-ty)@ry.T,low_d)
                z = tm.fit(x,y)
                for it in range(11):
                    rot,trans = transform(x,z)
                    witness = max(witness,lower_bound(gx,gy,rot,trans,low_d))
                    if it<10:
                        s = tm.squared_scaled(z,y,rna_scale(length))
                        z = tm.fit(x,y,(1+s)**-2)
                lo,quat,translation = witness
                den = length*B
                assert 0<=lo<=hi<=den
                decision = 'A' if 5*lo>=4*den else 'R' if 5*hi<4*den else 'U'
                item = by_pair[i,j]
                num = 'A' if fs(item)>=.8 else 'R' if float(item['match'])<.8 else 'U'
                if {num,decision}=={'A','R'}:
                    raise ArithmeticError((t,i,j))
                writer.writerow([t,i,j,role,lo,hi,den,num,decision,*quat,*translation])


if __name__=='__main__':
    audit(Path(sys.argv[1]))
