"""Multi-start fixed-correspondence superposition on CASP17 R2454 residual pairs."""
import argparse
import csv
import gzip
from itertools import combinations
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.md_r2454_cover import inputs
from benchmarks.remaining_poses import poses
from benchmarks.test_split import SEED


def witness(x,y,rot,trans):
    """x,y are rounded source integer grids in millionths of an angstrom."""
    unit=10**6
    a,b,c,w=map(int,np.rint(Rotation.from_matrix(rot).as_quat()*10**12))
    norm=a*a+b*b+c*c+w*w
    mat=np.array([[norm-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                  [2*(a*b+c*w),norm-2*(a*a+c*c),2*(b*c-a*w)],
                  [2*(a*c-b*w),2*(b*c+a*w),norm-2*(a*a+b*b)]],dtype=object)
    t=tuple(map(int,np.rint(trans*unit)))
    v=x.astype(object)@mat+(np.asarray(t,dtype=object)-y.astype(object))*norm
    score=0
    for row in v:
        # Taking a floor loses less than one grid tick. Rounding both input
        # triples contributes at most sqrt(3) ticks to a residual norm.
        r=isqrt(sum(int(k)**2 for k in row))//norm+3
        score+=10**15*600000**2//(600000**2+r*r)
    return score,22*10**15,(a,b,c,w),t


def search(x,y,initial,random_starts):
    rot,trans=poses(x,y,initial)
    delta=(x@rot+trans[:,None]-y)/.6
    site=1./(1.+np.einsum('kij,kij->ki',delta,delta))
    scores=site.mean(axis=1)
    best=int(scores.argmax())
    record=(float(scores[best]),rot[best].copy(),trans[best].copy())
    if record[0]>.80002:
        return record
    top=np.argpartition(scores,-24)[-24:]
    choices=np.unique(np.concatenate((top,random_starts)))
    weights=site[choices]**2
    previous=scores[choices]
    for _ in range(42):
        rot,trans=poses(x,y,weights)
        delta=(x@rot+trans[:,None]-y)/.6
        site=1./(1.+np.einsum('kij,kij->ki',delta,delta))
        scores=site.mean(axis=1)
        best=int(scores.argmax())
        if scores[best]>record[0]:
            record=(float(scores[best]),rot[best].copy(),trans[best].copy())
        if record[0]>.80002:
            break
        active=scores>previous+1e-12
        if not active.any():
            break
        previous=scores[active]
        weights=site[active]**2
    return record


def run(grid_path,cache,library_prior,output):
    model,_,fine,gaps,_=inputs(grid_path,cache,output.parent)
    with np.load(cache) as z:
        index=np.sort(np.random.default_rng(SEED).permutation(9045)[:1000])
        coords=z['coords'][index].astype(float)
    rejected=set()
    for path in library_prior:
        with path.open() as f:
            rejected.update((int(r['i']),int(r['j'])) for r in csv.DictReader(f) if int(r['rejected']))
    choose=np.array(list(combinations(range(22),3)))
    initial=np.zeros((len(choose)+1,22))
    initial[np.arange(len(choose))[:,None],choose]=1.
    initial[-1]=1.
    with gzip.open(output,'wt') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('i','j','archive_i','archive_j','feasible_float','accepted','lower_num','lower_den',
                         'qx','qy','qz','qw','tx','ty','tz','translation_den','site_weights','seconds'))
        for k,(i,j) in enumerate(gaps):
            if (i,j) in rejected:
                continue
            tick=perf_counter()
            rng=np.random.default_rng([SEED,i,j])
            extra=rng.choice(len(choose),24,replace=False)
            best,rot,trans=search(coords[i],coords[j],initial,extra)
            proof=('','',*(['']*7),'')
            accepted=0
            if best>=.8:
                num,den,q,t=witness(fine[i],fine[j],rot,trans)
                accepted=int(5*num>=4*den)
                proof=(num,den,*q,*t,10**6)
            sq=np.sum(((coords[i]@rot+trans-coords[j])/.6)**2,axis=1)
            weights=np.rint(1024/(1+sq)**2).astype(int)
            writer.writerow((i,j,model[i],model[j],best,accepted,*proof,
                             ' '.join(map(str,weights)),perf_counter()-tick))
            if k%100==0:
                f.flush()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('grid','cache','output'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--prior',type=Path,nargs='*',default=[])
    args=ap.parse_args()
    run(args.grid,args.cache,args.prior,args.output)
