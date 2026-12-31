"""Verify stored group-packing terms, using integer arithmetic after source loading."""
import argparse
import csv
import gzip
from itertools import combinations
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import int_length,scale_interval
from benchmarks.fractional_audit import UNIT,edge_lower,scale_upper
from benchmarks.trimmed_envelope_audit import WEIGHT_UNIT,horn_certificate,integer_group_loss


def verify_terms(x,y,dhi,terms):
    x,y=np.asarray(x,dtype=object),np.asarray(y,dtype=object)
    n=len(x)
    degree=[0]*n
    total=0
    for term in terms.split():
        sites,weight,claimed,targets=term.split(':')
        ids=list(map(int,sites.split(',')))
        weight,claimed=int(weight),int(claimed)
        if (len(ids)<2 or len(ids)!=len(set(ids)) or min(ids)<0 or max(ids)>=n
            or not 0<weight<=WEIGHT_UNIT or claimed<0):
            raise ArithmeticError('invalid group or weight')
        for i in ids:
            degree[i]+=weight
        if len(ids)==2:
            i,j=ids
            g=max(0,abs(int_length(x[i]-x[j])-int_length(y[i]-y[j]))-5)
            bound=edge_lower(g,dhi)
        else:
            thresholds=list(map(int,targets.split(',')))
            if len(thresholds)!=len(ids)+1 or thresholds[:2]!=[0,0] or min(thresholds)<0:
                raise ArithmeticError('invalid declared subset bounds')
            energy=[0,0]
            for k in range(2,len(ids)+1):
                v=thresholds[k]
                if v:
                    for group in combinations(ids,k):
                        ix=list(group)
                        if not horn_certificate(x[ix],y[ix],v):
                            raise ArithmeticError('unverified Horn threshold')
                p=isqrt(3*k)
                shift=p+(p*p!=3*k)
                energy.append(max(0,isqrt(v)-shift)**2)
            bound=integer_group_loss(energy,dhi*dhi)
        if bound<claimed:
            raise ArithmeticError('unverified group loss')
        total+=claimed*weight
    if max(degree)>WEIGHT_UNIT:
        raise ArithmeticError('sum of incident weights exceeds one')
    den=n*UNIT*WEIGHT_UNIT
    return den-total,den


def replay(path,fine):
    count=rejected=0
    with gzip.open(path,'rt') as f:
        target=None
        seen=set()
        for r in csv.DictReader(f):
            if r['target']!=target:
                target=r['target']
                with np.load(fine/(target+'.npz')) as arc:
                    arrays={10000:arc['coarse'],1000000:arc['fine']}
            units=int(r['units_per_angstrom'])
            coords=arrays[units]
            i,j=int(r['i']),int(r['j'])
            n=coords.shape[1]
            dhi=scale_upper(n) if units==1000000 else scale_interval(n)[1]
            if dhi!=int(r['scale_upper_ticks']) or (target,i,j) in seen:
                raise ArithmeticError('scale or pair identity mismatch')
            seen.add((target,i,j))
            num,den=verify_terms(coords[i],coords[j],dhi,r['terms'])
            ok=5*num<4*den
            if [num,den,int(ok)]!=[int(r[k]) for k in ('numerator','denominator','strictly_below_cutoff')]:
                raise ArithmeticError('rational score does not match')
            count+=1
            rejected+=ok
    return count,rejected


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('witnesses',type=Path)
    parser.add_argument('grids',type=Path)
    args=parser.parse_args()
    total,negative=replay(args.witnesses,args.grids)
    print(f'verified {total} integer packings; {negative} strictly below 0.8')
