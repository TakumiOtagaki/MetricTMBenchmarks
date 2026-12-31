"""Enumerate high-scoring R2454 pairs directly from source-coordinate enclosures."""
import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.closest_pool import survivors
from benchmarks.fractional_certified import table
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_positive_audit import fine_witness
from benchmarks.fractional_quantized import UNIT
from benchmarks.fractional_source_grids import ARCHIVE_SHA
from benchmarks.md_r2454_extend import internal_lengths
from benchmarks.md_top_pairs import box_test
from benchmarks.remaining_poses import explore
from benchmarks.test_split import SEED


def filtered_pairs(distances,threshold):
    n,sites=len(distances),22
    rng=np.random.default_rng(SEED)
    match=np.stack([np.sort(rng.permutation(sites).reshape(-1,2),axis=1) for _ in range(8)])
    all_edges=full_edges(sites)
    edge_id={tuple(edge):k for k,edge in enumerate(all_edges)}
    slots=np.asarray([[edge_id[tuple(e)] for e in m] for m in match])
    # One microangstrom-grid internal length differs from its source length
    # by at most sqrt(3) microangstroms. After dividing by 100 and flooring,
    # a difference between two floor lengths overstates the true gap by
    # less than 1 + 2*sqrt(3)/100 ticks. The table already subtracts five.
    lut=table(int(distances.max()),6000,8)
    budget=(1-threshold)*sites*UNIT
    cap=budget.numerator//budget.denominator
    count=0
    left,right=all_edges.T
    weights=np.zeros((sites,sites),np.int64)
    keep=[]
    for a in range(0,n,24):
        rowids=np.arange(a,min(a+24,n-1))
        if not len(rowids):
            continue
        ii=np.repeat(rowids,n-rowids-1)
        jj=np.concatenate([np.arange(i+1,n) for i in rowids])
        hits=survivors(distances,ii,jj,slots,lut,cap)
        count+=len(hits)
        for k in hits:
            i,j=ii[k],jj[k]
            terms=lut[abs(distances[i]-distances[j])//8]
            weights[left,right]=weights[right,left]=terms
            u,v=linear_sum_assignment(weights,maximize=True)
            # Both incident weights count toward each site's degree. Dividing
            # the directed assignment by two therefore gives a feasible bound.
            deficit=int(weights[u,v].sum())
            if deficit<=2*budget:
                keep.append((int(i),int(j)))
    return count,keep


def run(a):
    a.output.mkdir(exist_ok=False,parents=True)
    clock=process_time()
    with np.load(a.grid) as z:
        ids=z['model_id'];fine=z['fine'];grid=z['rigid']
        if str(z['source_sha256'])!=ARCHIVE_SHA['R2454'] or fine.shape!=(9045,22,3):
            raise ValueError('unexpected source grid')
    if a.roster:
        subset=np.loadtxt(a.roster,dtype=np.int64,ndmin=1)
        if len(subset)!=len(set(subset)) or len(subset)<2:raise ValueError('invalid archive IDs')
        loc={v:i for i,v in enumerate(ids)}
        take=[loc[k] for k in subset]
        ids,fine,grid=ids[take],fine[take],grid[take]
    dists=(internal_lengths(fine,full_edges(22))//100).astype(np.int32)
    fixed,retained=filtered_pairs(dists,a.cutoff)
    grid=np.ascontiguousarray(grid-((grid.min(axis=1)+grid.max(axis=1))//2)[:,None,:])
    if np.abs(grid).max()>10**7:raise ValueError('centered enclosure too large')
    fn=box_test(a.library)
    results=[];tau=a.cutoff
    tau_args=(tau.numerator,tau.denominator)
    with (a.output/'retained.csv').open('x') as stream:
        w=csv.writer(stream)
        w.writerow('i j model_i model_j label lower_num lower_den qx qy qz qw tx ty tz rotations translations'.split())
        for i,j in retained:
            stats=np.zeros(4,np.int64)
            decision=fn(grid[i],grid[j],22,180000,a.nodes,a.depth,stats,*tau_args,4)
            if decision not in (0,1):raise ArithmeticError('invalid rigid cutoff')
            label='R';num=0;den=1;q=[0]*4;t=[0]*3
            if not decision:
                x,y=fine[[i,j]].astype(float)/1e6
                _,rot,shift,_,_=explore(x,y,.6,np.random.default_rng([SEED,i,j]),48,100,target=float(tau)+.00001)
                num,den,q,t=fine_witness(fine[i],fine[j],rot,shift,600000)
                label='A' if Fraction(num,den)>=tau else 'U'
            w.writerow((i,j,ids[i],ids[j],label,num,den,*q,*t,*stats[:2]))
            results.append(label)
            stream.flush()
    record=dict(cutoff=str(tau),models=len(ids),pairs=len(ids)*(len(ids)-1)//2,
                fixed_survivors=fixed,fractional_survivors=len(retained),accepted=results.count('A'),
                unresolved=results.count('U'),source_sha256=ARCHIVE_SHA['R2454'],process_cpu_s=process_time()-clock)
    (a.output/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('grid','library','output'):p.add_argument(k,type=Path)
    p.add_argument('--cutoff',type=Fraction,default=Fraction(91,100))
    p.add_argument('--roster',type=Path,help='Optional text file of archive IDs')
    p.add_argument('--nodes',type=int,default=10000)
    p.add_argument('--depth',type=int,default=21)
    a=p.parse_args()
    if not Fraction(4,5)<=a.cutoff<1 or max(a.cutoff.numerator,a.cutoff.denominator)>1000000:
        p.error('expected a high rational cutoff with denominator at most one million')
    run(a)
