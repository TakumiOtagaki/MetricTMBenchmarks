"""Replay local-group TM-score exclusions with integer Horn certificates."""
import argparse
import csv
import gzip
from fractions import Fraction
from itertools import combinations
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import int_length,scale_interval
from benchmarks.fractional_audit import UNIT,edge_lower,scale_upper
from benchmarks.md_trimmed import positive_definite
from benchmarks.residual_layers import load_decoys
from benchmarks.trimmed_envelope import local_bounds,trimmed_curve

WEIGHT_UNIT=2**24


def integer_statistics(x,y):
    """Additive integer terms for the centered energy and Horn covariance."""
    x,y=np.asarray(x,dtype=object),np.asarray(y,dtype=object)
    q=(x*x+y*y).sum(axis=1,keepdims=True)
    xy=(x[:,:,None]*y[:,None,:]).reshape(len(x),9)
    return np.concatenate([x,y,q,xy],axis=1)


def horn_from_sums(stat,m,threshold):
    """Exact leading-principal-minor test using one subset's integer sums."""
    sx=tuple(map(int,stat[:3]))
    sy=tuple(map(int,stat[3:6]))
    energy=m*int(stat[6])-sum(v*v for v in sx+sy)
    h=[m*int(stat[7+3*i+j])-sx[i]*sy[j] for i in range(3) for j in range(3)]
    xx,xy,xz,yx,yy,yz,zx,zy,zz=h
    off=[-2*v for v in [yz-zy,zx-xz,xy-yx,xy+yx,xz+zx,yz+zy]]
    c=energy-m*threshold
    diag=[c-2*v for v in [xx+yy+zz,xx-yy-zz,yy-xx-zz,zz-xx-yy]]
    a,b,c,d,e,f=off
    matrix=[[diag[0],a,b,c],[a,diag[1],d,e],[b,d,diag[2],f],[c,e,f,diag[3]]]
    return positive_definite(matrix)


def horn_certificate(x,y,threshold):
    """Prove min proper SSE of this integer-coordinate subset exceeds threshold."""
    return horn_from_sums(integer_statistics(x,y).sum(axis=0),len(x),threshold)


def integer_energy(x,y,dhi,return_thresholds=False):
    """Lower squared normalized RMS-sum for each trimmed size, common denominator dhi²."""
    approx=trimmed_curve(np.asarray(x,dtype=float),np.asarray(y,dtype=float))[0]
    m=len(x)
    energy=[0,0]
    thresholds=[0,0]
    stats=integer_statistics(x,y)
    for k in range(2,m+1):
        proposed=max(0,int(approx[k]))
        for ids in combinations(range(m),k):
            sums=stats[list(ids)].sum(axis=0)
            while proposed and not horn_from_sums(sums,k,proposed):
                proposed=max(0,proposed-max(1,proposed//10**8))
        # Site perturbations are <sqrt(3) ticks for comparing the two source
        # structures. Triangle inequality on all k residuals costs <=sqrt(3k).
        extra=isqrt(3*k)
        extra+=int(extra*extra!=3*k)
        energy.append(max(0,isqrt(proposed)-extra)**2)
        thresholds.append(proposed)
    if return_thresholds:
        return energy,int(dhi)**2,thresholds
    return energy,int(dhi)**2


def integer_group_loss(energy,den):
    hull=[]
    for k,v in enumerate(energy):
        while len(hull)>=2:
            i,j=hull[-2:]
            if (energy[j]-energy[i])*(k-j)<=(v-energy[j])*(j-i):
                break
            hull.pop()
        hull.append(k)
    envelope=Fraction(0)
    for i,j in zip(hull,hull[1:]):
        delta=energy[j]-energy[i]
        step=j-i
        envelope+=Fraction(step*delta,den*step+delta)
    m=len(energy)-1
    trim=max(min(Fraction(k*energy[m-t],energy[m-t]+den*(k-t))
                 for k in range(t+1,m+1)) for t in range(m))
    return int(UNIT*max(trim,envelope))


def enclose(x,y,dhi,groups,weights,include_thresholds=False):
    x,y=np.asarray(x,dtype=object),np.asarray(y,dtype=object)
    if (len(groups)!=len(weights) or len(x)!=len(y) or x.ndim!=2 or y.shape!=x.shape
            or x.shape[1]!=3 or dhi<=0):
        raise ValueError('invalid traces, weights or distance scale')
    if any(not np.isfinite(w) or w<0 or w>1 for w in weights):
        raise ValueError('packing weights must be finite and in [0,1]')
    for group in groups:
        if (len(group)<2 or len(set(group))!=len(group)
                or any(not isinstance(i,(int,np.integer)) or i<0 or i>=len(x) for i in group)):
            raise ValueError('a group must contain distinct valid site indices')
    degree=[0]*len(x)
    loss=0
    used=[]
    for group,w in zip(groups,weights):
        units=int(w*WEIGHT_UNIT)
        if not units:
            continue
        for i in group:
            degree[i]+=units
        thresholds=[]
        if len(group)==2:
            i,j=group
            gap=max(0,abs(int_length(x[i]-x[j])-int_length(y[i]-y[j]))-5)
            value=edge_lower(gap,int(dhi))
        else:
            ids=list(group)
            energy,den,thresholds=integer_energy(x[ids],y[ids],dhi,True)
            value=integer_group_loss(energy,den)
        loss+=units*value
        used.append((group,units,value,thresholds) if include_thresholds else (group,units,value))
    if max(degree)>WEIGHT_UNIT:
        raise ValueError('rounded packing exceeds site capacity')
    den=len(x)*UNIT*WEIGHT_UNIT
    return den-loss,den,used


def certify_upper(x_ticks,y_ticks,scale_upper_ticks,maximum=8,partitions=4,seed=71,sparse=True):
    """Source-enclosing rational TM upper for two fixed-correspondence traces.

    Integer coordinates are rounded to the nearest source tick. The upper
    enclosure of the common distance scale must use the same ticks. Returns
    upper numerator, denominator and (residue group, weight units, loss units)
    terms; source inputs and these terms suffice to replay the certificate.
    """
    x,y=np.asarray(x_ticks),np.asarray(y_ticks)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or len(x)<2:
        raise ValueError('need two corresponding integer coordinate traces')
    if (not all(isinstance(v,(int,np.integer)) for coords in (x,y) for v in coords.flat)
        or not isinstance(scale_upper_ticks,(int,np.integer)) or scale_upper_ticks<=0):
        raise ValueError('coordinates and positive upper scale must use integer ticks')
    if not 3<=maximum<=16 or partitions<1:
        raise ValueError('choose group size 3 to 16 and a positive number of partitions')
    groups,weights=local_bounds(x.astype(float),y.astype(float),float(scale_upper_ticks),
                                maximum,partitions,seed,True,sparse=sparse)
    return enclose(x,y,int(scale_upper_ticks),groups,weights)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--decoys',type=Path,default=Path('/tmp/metrictm-test42'))
    p.add_argument('--fine',type=Path,help='source-verified coarse/fine target archives at 1e-6 angstrom')
    args=p.parse_args()
    selected={}
    for path in args.inputs:
        with gzip.open(path,'rt') as f:
            for row in csv.DictReader(f):
                if row['role']=='open' and float(row['both'])<.8:
                    key=(row['target'],int(row['i']),int(row['j']))
                    if key not in selected or float(row['both'])<float(selected[key]['both']):
                        selected[key]=row
    hashes={}
    with Path('results/test42/manifest.csv').open() as f:
        for row in csv.DictReader(f):
            if row['status']=='ok':
                hashes.setdefault(row['target'],[]).append(row['sha256'])
    with gzip.open(args.out,'xt',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['target','i','j','size','partitions','float_upper','numerator','denominator',
                    'strictly_below_cutoff','units_per_angstrom','scale_upper_ticks','terms'])
        for target,coords,d,seed in load_decoys(args.decoys):
            fine=None
            if args.fine is not None:
                with np.load(args.fine/(target+'.npz')) as arc:
                    fine,coarse=arc['fine'],arc['coarse']
                    for kk,h in enumerate(hashes[target]):
                        np.testing.assert_array_equal(coarse[kk],np.load(args.decoys/(h+'.grid.npy')))
            for (t,i,j),row in selected.items():
                if target!=t:
                    continue
                size,parts=int(row['size']),int(row['partitions'])
                groups,weights=local_bounds(coords[i],coords[j],d,size,parts,seed+1009*i+j,True,
                                            sparse=bool(int(row.get('sparse',0))))
                if fine is None:
                    x,y=[np.load(args.decoys/(hashes[t][idx]+'.grid.npy')) for idx in (i,j)]
                    unit,dhi=10000,scale_interval(len(x))[1]
                else:
                    x,y=fine[i],fine[j]
                    unit,dhi=1000000,scale_upper(len(x))
                num,den,used=enclose(x,y,dhi,groups,weights,True)
                terms=' '.join(','.join(map(str,g))+f':{z}:{v}:'+','.join(map(str,h))
                               for g,z,v,h in used)
                w.writerow([t,i,j,size,parts,row['both'],num,den,int(5*num<4*den),unit,dhi,terms])
            f.flush()


if __name__=='__main__':
    main()
