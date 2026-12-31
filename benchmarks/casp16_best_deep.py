"""Certify eligible model-to-native ranks with source poses and weighted rigid covers."""
import argparse
import csv
import ctypes
import tarfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.casp16_best_model import digest,strict_trace
from benchmarks.casp16_consensus_controls import proper_key
from benchmarks.closest_leverage import conditional_upper
from benchmarks.fractional_positive_audit import FINE,d_lower,fine_witness
from benchmarks.fractional_quantized import scale_upper
from benchmarks.md_r2454_reorient import exact_grid
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import rna_scale


FIELDS='target model representative top_model decision lower_num lower_den cutoff_num cutoff_den nodes depth rotations translations grid seconds qx qy qz qw tx ty tz'.split()


def read(root,path,target):
    with path.open() as f:
        rows={r['model']:r for r in csv.DictReader(f) if r['target']==target and abs(Fraction(r['official'])-Fraction(r['local_trace']))<=Fraction(55,100000)}
    with path.with_suffix('.inputs.csv').open() as f:
        hashes={r['file']:r['sha256'] for r in csv.DictReader(f) if r['target']==target}
    ref=root/'Targets_RNA'/(target+'.pdb')
    raw=ref.read_bytes()
    if digest(raw)!=hashes[ref.name]:raise ValueError('reference SHA mismatch')
    y=strict_trace(raw);ids=sorted(y)
    archive=root/'submissions'/(target+'.tar.gz')
    if digest(archive.read_bytes())!=hashes[archive.name]:raise ValueError('archive SHA mismatch')
    data={}
    with tarfile.open(archive) as tar:
        for entry in tar:
            name=Path(entry.name).name
            if not entry.isfile() or name not in rows:continue
            raw=tar.extractfile(entry).read()
            if digest(raw)!=hashes[name] or name in data:raise ValueError('bad member')
            m=strict_trace(raw)
            if any(m[i][0]!=y[i][0] for i in ids):raise ValueError('residue mismatch')
            data[name]=np.array([m[i][1] for i in ids],dtype=object)
    if data.keys()!=rows.keys():raise ValueError('missing model')
    return rows,data,np.array([y[i][1] for i in ids],dtype=object)


def microsites(x):
    exact=x*FINE
    if any(v.denominator!=1 for v in exact.ravel()):raise ValueError('inexact grid')
    return exact.astype(np.int64)


def refined(source,reference,row):
    x=source.astype(float);y=reference.astype(float)
    L=len(x);d=rna_scale(L)
    q=np.array([int(row[k]) for k in ('qx','qy','qz','qw')])
    t=np.array([int(row[k]) for k in ('tx','ty','tz')])/10000.
    z=((x@Rotation.from_quat(q).as_matrix()+t-y)/d)**2
    rng=np.random.default_rng(20261207)
    weights=np.stack([1/(1+z.sum(axis=1))**2,np.ones(L),*[np.isin(np.arange(L),rng.choice(L,max(3,L//3),replace=False)) for _ in range(5)]])
    winner=None;best=-1
    for _ in range(65):
        R,t=poses(x,y,weights)
        u=((x@R+t[:,None]-y)/d)**2
        s=1/(1+u.sum(axis=2))
        j=int(s.mean(axis=1).argmax())
        if s[j].mean()>best:
            best=s[j].mean();winner=R[j],t[j]
        weights=s*s
    r,t=winner
    num,den,q,tq=fine_witness(microsites(source),microsites(reference),r,t,d_lower(L,False,FINE))
    ws=np.rint(1024/(1+np.square((x@r+t-y)/d).sum(axis=1))**2).astype(np.int64)
    return Fraction(num,den),[*q,*tq],r,ws


def weighted_fn(lib):
    fn=ctypes.CDLL(str(lib.resolve())).rigid_reject_weighted_at
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    fn.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,
                 ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,ctypes.c_int64]
    fn.restype=ctypes.c_int
    return fn


def run(a):
    rows,source,y=read(a.root,a.scores,a.target)
    with a.prior.open() as stream:prior={r['model']:r for r in csv.DictReader(stream)}
    if prior.keys()!=rows.keys():raise ValueError('incomplete prior')
    geom=defaultdict(list)
    for name in sorted(source):geom[proper_key(microsites(source[name]))].append(name)
    active={}
    for names in geom.values():
        if any(prior[k]['decision'] in ('matching','rigid') for k in names):continue
        for name in names:
            active[name]=refined(source[name],y,rows[name])
    best_name=max(active,key=lambda k:active[k][0])
    best=active[best_name][0]
    cutoff=Fraction(best.numerator*10**6//best.denominator,10**6)
    if any(cutoff<Fraction(int(r['cutoff_numerator']),int(r['cutoff_denominator'])) for r in prior.values()):
        raise ValueError('new incumbent below previous exclusion cutoff')
    known={}
    for path in a.reuse:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                if r['target']!=a.target or Fraction(int(r['cutoff_num']),int(r['cutoff_den']))>cutoff:raise ValueError('replay cutoff')
                if r['decision'] in ('weighted_cover','affine','reused'):known[r['model']]=True
    yf=y.astype(float);_,_,axes=np.linalg.svd(yf-yf.mean(axis=0),full_matrices=False)
    orient=axes.T.copy()
    if np.linalg.det(orient)<0:orient[:,-1]*=-1
    S=Rotation.from_quat([3,5,7,19]).as_matrix() if a.orientation=='interior' else np.eye(3)
    L=len(y);fn=weighted_fn(a.library)
    choices=(400000,300000,250000,200000,100000,50000,25000,10000) if a.fine else (100000,50000,25000,10000)
    ygrid={units:exact_grid(y,orient,units)[0] for units in choices}
    # Begin with the closest feasible competitors so partial logs expose the
    # hard cases; previous rigid results need no second cover.
    order=sorted(geom.values(),key=lambda ns:-max((float(active[n][0]) for n in ns if n in active),default=-1))
    with a.out.open('x') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(FIELDS)
        for names in order:
            rep=max(names,key=lambda k:active[k][0]) if names[0] in active else names[0]
            tick=perf_counter();stats=np.zeros(4,np.int64);units=0
            if best_name in names:
                status='top_geometry'
            elif rep not in active:
                status='shallow'
            elif any(n in known for n in names):
                status='reused'
            else:
                lo,pose,r,w=active[rep]
                status='open'
                for units,gy in ygrid.items():
                    gx,_=exact_grid(source[rep],r@orient@S,units)
                    dhi=scale_upper(L,False,units)
                    if max(np.abs(gx).max(),np.abs(gy).max())<=10**7 and dhi<=10**6:break
                else:raise ValueError('extent')
                if a.affine:
                    hi=conditional_upper(gx,gy,d_lower(L,False,units),dhi,cutoff)
                    if hi is None or hi<cutoff:status='affine'
                if status=='open':
                    Emin=min(2**62,weighted_floor(gx,gy,w))
                    flag=fn(gx,gy,L,dhi,a.nodes,a.depth,stats,cutoff.numerator,cutoff.denominator,
                            4,w,Emin)
                    if flag not in (0,1):raise ValueError('invalid kernel input')
                    if flag:status='weighted_cover'
            sec=perf_counter()-tick
            for name in names:
                if name in active:lo,pose,*_=active[name]
                else:lo=Fraction(int(rows[name]['verified_lower_num']),int(rows[name]['verified_lower_den']));pose=['']*7
                writer.writerow([a.target,name,rep,best_name,status,lo.numerator,lo.denominator,
                                 cutoff.numerator,cutoff.denominator,a.nodes,a.depth,*stats[:2],units,sec,*pose])
            stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','scores','target','prior','library','out'):p.add_argument(name,type=str if name=='target' else Path)
    p.add_argument('--nodes',type=int,default=14000);p.add_argument('--depth',type=int,default=21)
    p.add_argument('--reuse',type=Path,nargs='*',default=[])
    p.add_argument('--orientation',choices=['interior','identity'],default='interior')
    p.add_argument('--affine',action='store_true');p.add_argument('--fine',action='store_true')
    run(p.parse_args())
