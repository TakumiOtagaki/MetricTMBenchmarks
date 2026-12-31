"""Upper-bound a high TM-score using affine least squares and site leverages."""
import argparse
import csv
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.rigid_quadratic import determinant, weighted_floor


def ceil_root(x):
    """Smallest nonnegative integer k with k² >= x, for a nonnegative rational."""
    x=Fraction(x)
    s=isqrt(x.numerator//x.denominator)
    return s+int(s*s*x.denominator<x.numerator)


def affine_residuals(x,y,weights=None):
    """Per-site squared affine least-squares residuals and diagonal leverages."""
    a=np.column_stack((x,np.ones(len(x),dtype=int))).astype(object)
    y=y.astype(object)
    w=np.ones(len(x),dtype=object) if weights is None else np.asarray(weights,dtype=object)
    gram=a.T@(w[:,None]*a)
    den=determinant(gram)
    if not den:
        raise ValueError('full-rank affine design required')
    cof=np.empty((4,4),dtype=object)
    for k,l in np.ndindex(4,4):
        sub=np.delete(np.delete(gram,k,axis=0),l,axis=1)
        cof[k,l]=(-1)**(k+l)*determinant(sub)
    adj=cof.T
    coeff=adj@(a.T@(w[:,None]*y))
    delta=a@coeff-y*den
    err=[Fraction(int(v@v),den*den) for v in delta]
    h=[Fraction(int(v@adj@v),den) for v in a]
    return err,h


def conditional_upper(x,y,dlo,dhi,threshold):
    """If T* >= threshold, this rational upper bound holds."""
    L=len(x)
    B=L*(1-threshold)
    if not 0<B<L:
        raise ValueError('conditional bound requires threshold strictly between 0 and 1')
    err,h=affine_residuals(x,y)
    E0=sum(err)
    if B<1:
        S=B*dhi*dhi/(1-B)
    else:
        # sqrt(S) <= sqrt(B) (d + max_i u_i); the affine leverage bound
        # controls max_i u_i by a constant plus sqrt(h_max)*sqrt(S).
        unit=10**8
        b=Fraction(ceil_root(B*unit*unit),unit)
        hmax=Fraction(ceil_root(max(h)*unit*unit),unit)
        if b*hmax>=1:return Fraction(1)
        constant=ceil_root(max(err))+hmax*ceil_root(3*L)+2
        S=(b*(dhi+constant)/(1-b*hmax))**2
    K=2**20
    for _ in range(30):
        grid_upper=(ceil_root(S)+ceil_root(3*L))**2
        if grid_upper<E0:
            return None
        radii=[ceil_root(e)+ceil_root(v*(grid_upper-E0))+2 for e,v in zip(err,h)]
        # Each a_i lies in [0,1] with sum <= B; the worst allocation to
        # bounded squared residuals spends the available mass on the largest.
        sorted_sq=sorted((v*v for v in radii),reverse=True)
        k=B.numerator//B.denominator
        new_S=min(S,B*dhi*dhi+sum(sorted_sq[:k])+(B-k)*sorted_sq[k])
        if new_S==S:
            break
        S=new_S
    # At every compatible pose, d²/(d²+r_i²) >= m_i/K.
    weights=np.array([K*dlo*dlo//(dlo*dlo+a*a) for a in radii],dtype=np.int64)
    upper=Fraction(1)
    lows=[0]*L; offset=0
    for _ in range(18):
        floor=weighted_floor(x,y,weights)
        upper=min(upper,1-Fraction(floor+offset,L*K*dhi*dhi))
        if upper<threshold or B<1:break
        # The same conditional objective supplies a weighted SSE budget.
        # Weighted affine regression bounds the original unweighted residual
        # at each row, since its evaluation functional has squared norm h_i.
        err,h=affine_residuals(x,y,weights)
        E0=sum(int(w)*v for w,v in zip(weights,err))
        if B*K*dhi*dhi<offset:return None
        G=(ceil_root(B*K*dhi*dhi-offset)+ceil_root(3*int(weights.sum())))**2
        if G<E0:return None
        uncertainty=[ceil_root(v*(G-E0))+2 for v in h]
        caps=[min(prev,ceil_root(e)+u) for prev,e,u in zip(radii,err,uncertainty)]
        lows=[max(prev,isqrt(e.numerator//e.denominator)-u) for prev,e,u in zip(lows,err,uncertainty)]
        if any(a>b for a,b in zip(lows,caps)):return None
        # Secant of the concave loss between the two squared residual bounds.
        denoms=[(dhi*dhi+a*a)*(dhi*dhi+b*b) for a,b in zip(lows,caps)]
        new_weights=np.array([K*dhi**4//v for v in denoms],dtype=np.int64)
        new_offset=sum(K*dhi*dhi*a*a*b*b//v for a,b,v in zip(lows,caps,denoms))
        if np.array_equal(new_weights,weights) and new_offset==offset:break
        weights,radii,offset=new_weights,caps,new_offset
    return upper


def adk(source,roster,output):
    from benchmarks.md_adk_source import scale_interval
    with np.load(source) as data:
        raw = data['coords']
        if raw.shape != (98,214,3) or raw.dtype != np.float32:
            raise ValueError('expected the 98 deposited AdK-DIMS C-alpha frames')
        if not np.array_equal(data['resids'], np.arange(1,215)):
            raise ValueError('different residue roster')
        if not np.isfinite(raw).all() or np.abs(raw).max() > 500:
            raise ValueError('coordinate range')
        fine = np.rint(raw.astype(np.float64)*10**6).astype(np.int64)
    dlo,dhi = scale_interval(10**6)
    with roster.open() as stream:
        rows=list(csv.DictReader(stream))
    threshold=max(Fraction(int(r['lower_num']),int(r['lower_den'])) for r in rows)
    with output.open('x') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow('i j conditional_upper_num conditional_upper_den below_incumbent reason'.split())
        for r in rows:
            i,j=int(r['i']),int(r['j'])
            upper=conditional_upper(fine[i],fine[j],dlo,dhi,threshold)
            if upper is None:
                out.writerow([i,j,'','',1,'affine_SSE_exceeds_budget'])
            else:
                out.writerow([i,j,upper.numerator,upper.denominator,int(upper<threshold),'weighted_Horn'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','roster','output'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    adk(args.source,args.roster,args.output)
