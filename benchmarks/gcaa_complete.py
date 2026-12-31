"""Enumerate every packed-lattice GCAA pair above 0.8 without prior pair labels."""
import argparse
import csv
import hashlib
from math import isqrt
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.fractional_matching import EdgeSet,full_edges
from benchmarks.md_exact_residual import open_roster,shortfall_floor
from benchmarks.md_residual_poses import explore
from benchmarks.md_xtc_audit import exact_pose
from benchmarks.weight_space import load_fn,prepare,search


def dense(candidates,milli,edges):
    unit=10**7
    lut=np.array([shortfall_floor(g,1000,unit) for g in range(int(milli.max())+1)],np.int32)
    keep=[]
    for start in range(0,len(candidates),512):
        block=candidates[start:start+512]
        gaps=np.maximum(0,np.abs(milli[block[:,0]]-milli[block[:,1]])-1)
        batch=np.zeros((len(block),8,8),np.int32)
        batch[:,edges[:,0],edges[:,1]]=batch[:,edges[:,1],edges[:,0]]=lut[gaps]
        for ab,weights in zip(block,batch):
            rows,cols=linear_sum_assignment(weights,maximize=True)
            # Half the assignment weight is a feasible residue budget.
            if 5*int(weights[rows,cols].sum())<=2*8*unit:
                keep.append(ab)
    return np.array(keep,dtype=np.int64).reshape(-1,2)


def run(a, archive=None):
    start=perf_counter();cpu=process_time()
    if archive is None:
        with np.load(a.source) as z:xyz=z['xyz_milli']
    else:
        xyz=archive
    if xyz.shape!=(28560,8,3) or xyz.dtype!=np.int64:
        raise ValueError('expected full packed lattice in millangstroms')
    if hashlib.sha256(xyz.astype('<i8').tobytes()).hexdigest()!='9aee71b99201d242a7688dc015f34c646883254f5c79910c78d988193815203d':
        raise ValueError('input SHA-256 mismatch')
    ids=np.arange(len(xyz)) if a.roster is None else np.loadtxt(a.roster,dtype=np.int64,ndmin=1)
    if len(ids)<2 or np.any(ids<0) or np.any(ids>=len(xyz)) or len(np.unique(ids))!=len(ids):
        raise ValueError('expected at least two distinct original frame IDs')
    if a.roster is not None:
        xyz=xyz[ids]
    graph=EdgeSet(8,full_edges(8))
    millis=[]
    for i,j in graph.edges:
        delta=xyz[:,i]-xyz[:,j]
        millis.append([isqrt(int(s)) for s in np.square(delta).sum(axis=1)])
    milli=np.array(millis,np.int64).T
    fn=load_fn(a.weights)
    last=start;lastcpu=cpu
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'stages.csv').open('x') as file:
        w=csv.writer(file,lineterminator='\n')
        w.writerow('stage input_pairs accepted rejected unresolved wall_s cpu_s'.split())
        n=len(xyz)*(len(xyz)-1)//2
        def log(name,pairs,accepted,rejected,unknown):
            nonlocal last,lastcpu
            if pairs!=accepted+rejected+unknown:
                raise ValueError('invalid partition')
            now=perf_counter();cpu_now=process_time()
            w.writerow([name,pairs,accepted,rejected,unknown,now-last,cpu_now-lastcpu]);file.flush()
            last=now;lastcpu=cpu_now
        log('read_and_prepare',n,0,0,n)
        pairs=np.column_stack(open_roster(milli,graph,a.screen,audit_small=False))
        log('fixed_8',n,0,n-len(pairs),len(pairs))
        rem=dense(pairs,milli,graph.edges)
        log('all_edges',len(pairs),0,len(pairs)-len(rem),len(rem))
        unknown=[]
        for i,j in rem:
            proof=prepare(xyz[i],xyz[j],flags=0)
            if not search(fn,proof,1,0,a.first_cap)[0]:
                unknown.append((i,j))
        log('score_boxes_first',len(rem),0,len(rem)-len(unknown),len(unknown))
        open_pairs=[]
        with (a.out/'positives.csv').open('x') as f:
            out=csv.writer(f,lineterminator='\n')
            out.writerow('frame1 frame2 lower_num lower_den qx qy qz qw tx ty tz translation_den'.split())
            names='qx qy qz qw tx ty tz translation_den'.split()
            for i,j in unknown:
                _,candidate=explore(xyz[i]/1000.,xyz[j]/1000.)
                if candidate is not None:
                    _,_,*pose=candidate
                    vals=[*pose,10**12]
                    lo=exact_pose(xyz[i],xyz[j],dict(zip(names,vals)))
                    if lo*5>=4:
                        out.writerow([ids[i],ids[j],lo.numerator,lo.denominator,*vals])
                        continue
                open_pairs.append((i,j))
        log('fit_and_replay',len(unknown),len(unknown)-len(open_pairs),0,len(open_pairs))
        with (a.out/'open.csv').open('x') as f:
            wopen=csv.writer(f,lineterminator='\n');wopen.writerow(['frame1','frame2'])
            count=0
            for i,j in open_pairs:
                p=prepare(xyz[i],xyz[j],flags=0)
                if not search(fn,p,1,0,a.final_cap)[0]:
                    wopen.writerow([ids[i],ids[j]]);count+=1
        log('score_boxes_final',len(open_pairs),0,len(open_pairs)-count,count)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('source','screen','weights','out'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--roster',type=Path,help='Optional list of distinct zero-based archive frame IDs.')
    parser.add_argument('--first-cap',type=int,default=512)
    parser.add_argument('--final-cap',type=int,default=50000)
    run(parser.parse_args())
