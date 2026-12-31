"""Threshold decisions for GCAA using the packed XTC coordinate integers directly."""
import argparse
import csv
import hashlib
from collections import Counter
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.fractional_matching import EdgeSet, full_edges
from benchmarks.md_exact_residual import DYADIC, fractional_roster, open_roster
from benchmarks.md_trimmed import excluded
from benchmarks.residual_cut import bound


def exact_pose(x,y,row):
    q=np.array([int(row[k]) for k in ('qx','qy','qz')],dtype=object)
    w=int(row['qw'])
    n=sum(k*k for k in q)+w*w
    tr=[Fraction(int(row[k]),int(row['translation_den'])) for k in ('tx','ty','tz')]
    total=Fraction(0)
    for a,b in zip(x,y):
        raw=np.array([Fraction(int(k),1000) for k in a],dtype=object)
        cross=np.cross(q,raw)
        rotated=raw+2*(np.cross(q,cross)-w*cross)/n
        square=sum((floatfree+t-Fraction(int(target),1000))**2 for floatfree,t,target in zip(rotated,tr,b))
        total+=Fraction(9,100)/(Fraction(9,100)+square)
    return total/len(x)


def run(packed,decoded,library,folder):
    with np.load(packed) as z:
        raw=z['xyz_milli']
    with np.load(decoded) as z:
        dyadic=z['coords'].astype(float)
    if hashlib.sha256(raw.astype('<i8').tobytes()).hexdigest()!='9aee71b99201d242a7688dc015f34c646883254f5c79910c78d988193815203d':
        raise ValueError('Packed-coordinate digest mismatch')
    np.testing.assert_array_equal(np.rint(dyadic*1000).astype(np.int64),raw)
    # The existing covers and all interval upper endpoints use this grid.
    np.testing.assert_array_equal(np.rint(dyadic*10000).astype(np.int64),10*raw)
    graph=EdgeSet(8,full_edges(8))
    fine=np.empty((len(raw),len(graph.edges)),dtype=np.int64)
    milli=np.empty_like(fine)
    for k,(i,j) in enumerate(graph.edges):
        delta=raw[:,i]-raw[:,j]
        square=(delta*delta).sum(axis=1)
        milli[:,k]=[isqrt(int(p)) for p in square]
        fine[:,k]=[isqrt(int(p)*DYADIC**2)//1000 for p in square]
    first,second=open_roster(milli,graph,library)
    keep,*_=fractional_roster(raw/1000,graph,fine,first,second)
    counts=Counter()
    counts['eight_matchings']=len(raw)*(len(raw)-1)//2-len(first)
    counts['fractional']=int(np.count_nonzero(~keep))
    covered=set()
    for stage in ('rigid2000','rigid20000','rigid200000','rigid1000000'):
        with (folder/(stage+'.csv')).open() as f:
            covered.update((int(r['frame1']),int(r['frame2'])) for r in csv.DictReader(f) if int(r['rejected']))
    with (folder/'score_brackets.csv').open() as f:
        bracket={(int(r['frame1']),int(r['frame2'])):r for r in csv.DictReader(f)}
    with (folder/'verified_positives.csv').open() as f:
        original={(int(r['frame1']),int(r['frame2'])):r for r in csv.DictReader(f)}
    if bracket.keys()!=original.keys():
        raise ValueError('Pose record mismatch')
    accepted=set()
    missing=[]
    integer=raw.astype(object)
    for a,b in zip(first[keep],second[keep]):
        pair=int(a),int(b)
        label=excluded(integer[a],integer[b],1000)
        if label:
            counts[label]+=1
            continue
        gaps=np.zeros((8,8),dtype=np.int64)
        gaps[np.triu_indices(8,1)]=np.maximum(0,np.abs(fine[a]-fine[b])-1)
        num,den,_=bound(gaps+gaps.T,(3*DYADIC+9)//10)
        if 5*num>den:
            counts['flow']+=1
        elif pair in covered:
            counts['rotation_translation']+=1
        elif pair in original and exact_pose(raw[a],raw[b],original[pair])>=Fraction(4,5):
            counts['accepted']+=1
            accepted.add(pair)
        else:
            missing.append(pair)
    if missing or accepted!=original.keys():
        raise ArithmeticError(f'Uncovered ids: {missing}; accepted {accepted}')
    if sum(counts.values())!=len(raw)*(len(raw)-1)//2:
        raise ArithmeticError('Incomplete partition')
    with (folder/'xtc_lattice_scores.csv').open('w') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(('frame1','frame2','lower_num','lower_den','upper_num','upper_den'))
        intervals={}
        for (a,b),r in bracket.items():
            low=exact_pose(raw[a],raw[b],r)
            high=Fraction(int(r['upper_num']),int(r['upper_den']))
            if not Fraction(4,5)<=low<high<Fraction(19,20):
                raise ArithmeticError('Inconsistent exact-source bracket')
            intervals[a,b]=low,high
            w.writerow((a,b,low.numerator*10**15//low.denominator,10**15,high.numerator,high.denominator))
    winner=max(intervals,key=lambda k:intervals[k][0])
    if any(hi>intervals[winner][0] for k,(_,hi) in intervals.items() if k!=winner):
        raise ArithmeticError('Top pair not separated on the packed source')
    with (folder/'xtc_lattice_decisions.csv').open('w') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(('stage','decisions'))
        for stage in ('eight_matchings','fractional','seven','six','flow','rotation_translation','accepted'):
            w.writerow((stage,counts[stage]))
    print('Distinct accepted pairs, unique top pair, max decoder difference (Å)',
          len(accepted),winner,np.abs(dyadic-raw/1000).max())


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('packed','decoded','library','folder'):
        a.add_argument(name,type=Path)
    arg=a.parse_args()
    run(arg.packed,arg.decoded,arg.library,arg.folder)
