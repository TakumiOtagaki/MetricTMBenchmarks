"""Bound the best fixed-correspondence model-to-native score in a CASP16 roster."""
import argparse
import csv
import hashlib
import tarfile
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.casp16_pose_audit import strict_trace
from benchmarks.casp16_consensus_controls import proper_key
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_certified import features,table
from benchmarks.fractional_quantized import UNIT,scale_upper
from benchmarks.rigid_pilot import load_cutoff
from benchmarks.verify_witnesses import replay
from benchmarks.certificate_audit import scale_interval


def grid(sites):
    # Input PDB coordinates have precision no finer than 0.001 angstrom.
    exact = [[v*10000 for v in row] for row in sites]
    if any(v.denominator!=1 for row in exact for v in row):
        raise ValueError('inexact source grid')
    x = np.array(exact,dtype=np.int64)
    return x-((x.max(axis=0)+x.min(axis=0))//2)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(a):
    with a.scores.open() as f:
        rows = [r for r in csv.DictReader(f) if r['target']==a.target and
                abs(Fraction(r['official'])-Fraction(r['local_trace']))<=Fraction(55,100000)]
    with a.scores.with_suffix('.inputs.csv').open() as f:
        sums = {r['file']:r['sha256'] for r in csv.DictReader(f) if r['target']==a.target}
    refpath = a.root/'Targets_RNA'/(a.target+'.pdb')
    raw = refpath.read_bytes()
    if digest(raw)!=sums[refpath.name]:
        raise ValueError('reference checksum')
    ref = strict_trace(raw)
    ids = sorted(ref)
    L = len(ids)
    ydec = [ref[i][1] for i in ids]
    tarpath=a.root/'submissions'/(a.target+'.tar.gz')
    if digest(tarpath.read_bytes())!=sums[tarpath.name]:
        raise ValueError('submission archive checksum')
    names={r['model'] for r in rows}
    xdec={}
    with tarfile.open(tarpath) as tar:
        for member in tar:
            name=Path(member.name).name
            if name in names and member.isfile():
                raw=tar.extractfile(member).read()
                if digest(raw)!=sums[name] or name in xdec:
                    raise ValueError((name,'member'))
                trace=strict_trace(raw)
                if any(ref[i][0]!=trace[i][0] for i in ids):
                    raise ValueError((name,'sequence'))
                xdec[name]=[trace[i][1] for i in ids]
    if len(xdec)!=len(rows):
        raise ValueError('incomplete submitted roster')
    winner=max(rows,key=lambda r:Fraction(int(r['verified_lower_num']),int(r['verified_lower_den'])))
    best=winner['model']
    lower=replay(xdec[best],ydec,winner,Fraction(scale_interval(L)[0],10000))
    assert lower>=Fraction(int(winner['verified_lower_num']),int(winner['verified_lower_den']))
    cutoff=lower.numerator*100000//lower.denominator
    dhi=scale_upper(L,False,10000)
    names=sorted(xdec)
    xs=np.array([grid(xdec[name]) for name in names])
    y=grid(ydec)
    keys={name:proper_key(x) for name,x in zip(names,xs)}
    edges=full_edges(L)
    vec=features(np.concatenate((xs,y[None])),edges)
    if np.abs(xs).max()>5000000 or np.abs(y).max()>5000000 or dhi>200000:
        raise ValueError('outside integer table domain')
    lut=table(int(vec.max()),dhi,8)
    K=np.zeros((L,L),np.int64)
    results={}
    if a.prior:
        with a.prior.open() as f:
            for r in csv.DictReader(f):
                if int(r['cutoff_numerator'])!=cutoff or r['top_model']!=best:
                    raise ValueError('incompatible prior')
                if r['decision'] not in ('open','top_geometry'):
                    results[keys[r['model']]]=r['decision']
    fn=load_cutoff(a.library)
    with a.out.open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target model top_model cutoff_numerator cutoff_denominator upper_num upper_den decision rotations translations seconds'.split())
        for i,name in enumerate(names):
            start=perf_counter()
            v=lut[np.abs(vec[i]-vec[-1])//8]
            K[edges[:,0],edges[:,1]]=K[edges[:,1],edges[:,0]]=v
            rr,cc=linear_sum_assignment(K,maximize=True)
            den=2*L*UNIT
            upper=den-int(K[rr,cc].sum())
            stats=np.zeros(4,dtype=np.int64)
            key=keys[name]
            if key==keys[best]:
                decision='top_geometry'
            elif key in results:
                decision=results[key]
            elif upper*100000<cutoff*den:
                decision='matching'
            else:
                flag=fn(xs[i],y,L,dhi,a.nodes,a.depth,stats,cutoff,100000,4)
                if flag<0:
                    raise ValueError('invalid pose-cover input')
                decision='rigid' if flag else 'open'
            if decision!='open':
                results[key]=decision
            w.writerow([a.target,name,best,cutoff,100000,upper,den,decision,*stats[:2],perf_counter()-start])
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','scores','target','library','out'):
        p.add_argument(k,type=str if k=='target' else Path)
    p.add_argument('--nodes',type=int,default=1500)
    p.add_argument('--depth',type=int,default=15)
    p.add_argument('--prior',type=Path)
    run(p.parse_args())
