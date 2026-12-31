"""Compute only pivot intervals, then compare metric additions to cheap direct screening."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from benchmarks.adk_threshold_graph import interval_table
from benchmarks.fractional_quantized import UNIT,GRID
from benchmarks.md_adk_consensus import common_grid,compare
from benchmarks.md_adk_exact import lower,SCALE_UNIT
from benchmarks.md_adk_pivots import fits,farther,lcm
from benchmarks.md_adk_source import direct_trace,scale_interval
from benchmarks.remaining_poses import poses
from benchmarks.test_split import SEED


def source_lower(x,raw,i,j,d,dlo):
    weight=np.ones((1,len(x[i])))
    answers=[]
    for k in range(11):
        r,t=poses(x[i],x[j],weight)
        delta=(x[i]@r[0]+t[0]-x[j])/d
        weight=(1+np.square(delta).sum(axis=1)[None])**-2
        if k in (0,10):
            q=tuple(map(int,np.rint(Rotation.from_matrix(r[0]).as_quat()*10**10)))
            tr=tuple(map(int,np.rint(t[0]*10**8)))
            num,den=lower(raw[i],raw[j],q,tr,10**8,dlo)
            answers.append((num,den))
    return answers


def run(source,cache,folder):
    times={}
    def clock(stage,start):
        times[stage]=times.get(stage,0)+process_time()-start
    t0=process_time();x,raw,_=direct_trace(source,cache)
    L=x.shape[1];dlo,dhi=scale_interval(SCALE_UNIT);d=(dlo+dhi)/(2*SCALE_UNIT)
    grid=np.rint(x*GRID).astype(np.int64)
    clock('direct_DCD_read_and_grid',t0)
    t0=process_time()
    edges,feat,lookup,_=interval_table(grid,L)
    off=np.zeros((L,L),dtype=int);a,b=edges.T
    off[a,b]=off[b,a]=np.arange(len(edges))
    rng=np.random.default_rng(SEED)
    eight=np.stack([rng.permutation(L).reshape(-1,2) for _ in range(8)])
    match=off[eight[:,:,0],eight[:,:,1]]
    clock('all_internal_distances_and_lookup',t0)
    W=np.zeros((L,L),dtype=np.int64);ud=2*L*UNIT
    ld=L*10**12;den=lcm(lcm(ud,ld),100)
    truth={}
    with np.load(folder/'labels.npz') as z:
        for tau in (80,90,95):
            truth[tau]={tuple(sorted((int(i),int(j)))):int(v) for i,j,v in zip(z['i'],z['j'],z[f'tau_{tau}'])}
    controls=[]
    for name,piv,hold in [('five-even',[0,24,49,73,97],[k for k in range(98) if k not in {0,24,49,73,97}]),
                          ('prefix-five',[0,12,24,36,48],list(range(49,98)))]:
        edges_used=0
        know={};own={}
        for p in piv:
            for j in hold:
                t0=process_time()
                i,k=sorted((p,j));lo=source_lower(x,raw,i,k,d,dlo)
                clock(name+'_five_pivot_poses',t0)
                t0=process_time()
                w=lookup[np.abs(feat[i]-feat[k])//8]
                W[a,b]=W[b,a]=w
                rr,cc=linear_sum_assignment(W,maximize=True)
                if not np.array_equal(rr,np.arange(L)) or not np.array_equal(np.sort(cc),rr):
                    raise ArithmeticError('Invalid assignment')
                active=rr!=cc
                shortage=int(w[off[rr[active],cc[active]]].sum())
                # Self loops have zero weight in W.
                if shortage!=int(W[rr,cc].sum()):raise ArithmeticError('Bad lookup index')
                far=shortage*(den//ud)
                know[p,j]=(far,[den-n*(den//v) for n,v in lo])
                edges_used+=1;clock(name+'_fractional_uppers',t0)
        t0=process_time()
        for j in hold:
            r,t=poses(x[j],x[piv[0]],np.ones((1,L)))
            own[j]=common_grid(raw[j],r[0],t[0],10**6)[0]
        clock(name+'_common_frame_preparation',t0)
        dlo_common=scale_interval(10**6)[0]
        hold_pairs=[(i,j) for h,i in enumerate(hold) for j in hold[h+1:]]
        direct={}
        t0=process_time()
        for i,j in hold_pairs:
            dn,dd=compare(own[i],own[j],dlo_common)
            w=lookup[np.abs(feat[i,match]-feat[j,match])//8]
            fixed_upper=L*UNIT-int(w.sum(axis=1).max())
            direct[i,j]=(dn,dd,fixed_upper,L*UNIT)
        clock(name+'_direct_common_and_fixed_scores',t0)
        t0=process_time()
        for tau in (80,90,95):
            for fit_name,it in [('Kabsch',0),('ten reweighted Kabsch',1)]:
                counts=np.zeros(9,dtype=np.int64)
                cutoff=den*(100-tau)//100
                for i,j in hold_pairs:
                    pos=neg=False
                    for p in piv:
                        fi,ni=know[p,i];fj,nj=know[p,j]
                        pos|=fits(ni[it],nj[it],cutoff)
                        neg|=farther(fi,nj[it],cutoff) or farther(fj,ni[it],cutoff)
                    dn,dd,un,ud0=direct[i,j]
                    base_pos=100*dn>=tau*dd;base_neg=100*un<tau*ud0
                    gold=truth[tau][i,j]
                    if ((pos or base_pos) and gold!=1) or ((neg or base_neg) and gold!=-1):
                        raise ArithmeticError('Inconsistent certified transfer or direct screen')
                    counts+=np.array([gold==1,gold==-1,base_pos,base_neg,pos,neg,
                                      pos and not base_pos,neg and not base_neg,
                                      not (base_pos or base_neg or pos or neg)],dtype=np.int64)
                controls.append((name,' '.join(map(str,piv)),fit_name,tau,len(hold_pairs),edges_used,*counts))
        clock(name+'_metric_comparisons_and_tallies',t0)
    with (folder/'pivot_direct_control.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('policy pivots fit tau_percent heldout_pairs pivot_pairs true_positive true_negative direct_common_accepts direct_matching_rejects pivot_accepts pivot_rejects added_accepts added_rejects combined_open'.split())
        w.writerows(controls)
    with (folder/'pivot_direct_cpu.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(('stage','process_cpu_s'));w.writerows(times.items())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','cache','folder'):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.source,a.cache,a.folder)
