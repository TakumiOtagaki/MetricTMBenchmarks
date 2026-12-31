"""Enclose the physical distance scale at which a deposited conformer pair reaches 0.8."""
import argparse
import csv
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.certificate_audit import transform
from benchmarks.joint_consensus import integer_matrix
from benchmarks.nmr_thresholds import fits
from benchmarks.rigid_pilot import load_cutoff


def first_satisfying(test, hi=1000):
    """Smallest positive integer scale that passes this monotone test."""
    while not test(hi):
        hi *= 2
        if hi>10000000:
            raise ValueError('implausibly large scale in angstroms')
    lo=0
    while hi-lo>1:
        mid=(lo+hi)//2
        if test(mid):
            hi=mid
        else:
            lo=mid
    return hi


def proposal(x,y):
    # Scores are optimized only to suggest feasible rotations and translations.
    # Returned poses are certified independently. q-D units are 0.001 A.
    d=2.
    best=None
    for _ in range(8):
        _,z=fits(x[None],y[None],d)
        sq=np.square(z[0]-y).sum(axis=1)
        first=first_satisfying(lambda v:np.mean(v*v/(v*v+1e6*sq))>=.8)
        if best is not None and first>=best[0]:
            break
        best=(first,*transform(x,z[0]))
        d=max(.0001,first/1000.)
    return best


def positive_threshold(x,y,grid):
    _,rot,tr=proposal(x,y)
    q=np.rint(Rotation.from_matrix(rot).as_quat()*10**8).astype(np.int64)
    shift=np.rint(tr*10**5).astype(np.int64)
    den,mat=integer_matrix(q)
    diff=grid[0].astype(object)@mat+(shift.astype(object)-grid[1].astype(object))*den
    radii=[isqrt(sum(int(v)**2 for v in vec))//den+3 for vec in diff]
    unit=10**12
    def score(d_milli):
        d=(100*d_milli)**2
        return sum(unit*d//(d+v*v) for v in radii)
    D=len(x)*unit
    hi=first_satisfying(lambda v:5*score(v)>=4*D)
    return hi,score(hi),D,q,shift


def run(a):
    fn=load_cutoff(a.lib)
    prior={}
    if a.prior:
        with a.prior.open() as f:
            prior={r['target']:r for r in csv.DictReader(f)}
    with a.manifest.open() as f:
        roster=[r for r in csv.DictReader(f) if r['status']=='included']
    if a.targets:
        roster=[r for r in roster if r['target'] in a.targets]
    with np.load(a.cache) as data,a.out.open('x') as stream:
        fields='target sites a b kind low_milli high_milli lower_num lower_den qx qy qz qw tx ty tz translation_den d_num d_den rotations translations attempts seconds'.split()
        w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');w.writeheader()
        for row in roster:
            t=row['target'];start=perf_counter()
            x,y=data[t+'_native'][:2]
            g=data[t+'_medium'][:2]
            hi,num,den,q,tr=positive_threshold(x,y,g)
            low=0
            if t in prior:
                old=prior[t]
                if int(old['high_milli'])!=hi:
                    raise ValueError('different positive score/pose proposal')
                low=int(old['low_milli'])
            units=100000 if hi<=10000 else 10000
            selected=g if units==100000 else data[t+'_grid'][:2]
            centered=np.ascontiguousarray(selected-((selected.min(axis=1)+selected.max(axis=1))//2)[:,None,:])
            if np.abs(centered).max()>10**7:
                raise ValueError('outside pose-cover domain')
            rotations=translations=attempts=0
            for delta in a.gaps:
                cutoff=hi-delta
                if cutoff<=low or cutoff<1:continue
                stats=np.zeros(4,np.int64)
                v=fn(centered[0],centered[1],len(x),cutoff*(units//1000),a.nodes,a.depth,stats,4,5,4)
                if v<0:
                    raise ValueError((t,'invalid rigid cover input'))
                rotations+=int(stats[0]);translations+=int(stats[1]);attempts+=1
                if v:
                    low=cutoff
                    break
            vals=[t,len(x),1,2,'native',low,hi,num,den,*q,*tr,100000,hi,1000,rotations,translations,attempts,perf_counter()-start]
            w.writerow(dict(zip(fields,vals)));stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','manifest','lib','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--targets',nargs='+')
    p.add_argument('--prior',type=Path)
    p.add_argument('--gaps',nargs='+',type=int,default=[20,100,300,1000])
    p.add_argument('--nodes',type=int,default=6000)
    p.add_argument('--depth',type=int,default=21)
    a=p.parse_args()
    if not a.gaps or min(a.gaps)<=0 or sorted(set(a.gaps))!=a.gaps:
        p.error('supply positive increasing physical-scale gaps in thousandths of an angstrom')
    run(a)
