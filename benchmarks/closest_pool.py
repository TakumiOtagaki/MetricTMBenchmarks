"""Certify the closest pair in a fixed pool, starting from a feasible score."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from benchmarks.fractional_certified import features,table
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_positive_audit import FINE, fine_witness,d_lower
from benchmarks.fractional_quantized import UNIT,scale_upper
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import SEED,fit,rna_scale


@njit(cache=True)
def common_scores(z,ii,jj,d):
    ans=np.empty(len(ii))
    for k in range(len(ii)):
        total=0.
        for h in range(z.shape[1]):
            sq=0.
            for u in range(3):sq+=(z[ii[k],h,u]-z[jj[k],h,u])**2
            total+=1/(1+sq/(d*d))
        ans[k]=total/z.shape[1]
    return ans


@njit(cache=True)
def survivors(f,ii,jj,match,lut,limit):
    take=np.ones(len(ii),dtype=np.bool_)
    for k in range(len(ii)):
        for row in match:
            loss=0
            for e in row:
                loss+=lut[abs(f[ii[k],e]-f[jj[k],e])//8]
                if loss>limit:
                    take[k]=False
                    break
            if not take[k]:break
    return np.flatnonzero(take)


def attained(x,y,gx,gy,d,dlo):
    w=np.ones((1,len(x)))
    best=-1.;pose=None
    for _ in range(30):
        r,t=poses(x,y,w)
        delta=(x@r[0]+t[0]-y)/d
        s=1/(1+np.einsum('ij,ij->i',delta,delta));value=s.mean()
        if value>best:
            best=value;pose=r[0],t[0]
        w=(s*s)[None,:]
    num,den,q,tr=fine_witness(gx,gy,*pose,dlo)
    return Fraction(num,den),list(q)+list(tr)


def run(a):
    with np.load(a.grid) as z:coarse=z['coarse'];fine=z['fine']
    with a.roster.open() as f:rows=list(csv.DictReader(f))
    with np.load(a.pool) as z:
        ids=z['names' if a.protein else 'model_id']
        selected=np.array([int(r['cache_index']) for r in rows])
        if len(rows)<2 or list(map(int,[r['local_index'] for r in rows]))!=list(range(len(rows))):
            raise ValueError('expected ordered, contiguous local roster IDs')
        if len(set(selected))!=len(rows) or np.any(selected<0) or np.any(selected>=len(ids)):
            raise ValueError('duplicate or out-of-range cache index')
        if list(map(str,ids[selected]))!=[r['archive_identifier'] for r in rows]:raise ValueError('model identity mismatch')
        x=z['coords'][selected].astype(float)
    if x.shape!=coarse.shape or fine.shape!=coarse.shape:raise ValueError('grid mismatch')
    if a.starts<1 or x.ndim!=3 or x.shape[2]!=3 or not 2<=x.shape[1]<=1000:
        raise ValueError('expected positive seed count and between 2 and 1000 three-dimensional sites')
    if not np.isfinite(x).all() or abs(x).max()>500:
        raise ValueError('coordinates outside the validated 500 Angstrom range')
    for grid,scale in ((coarse,10000),(fine,FINE)):
        if grid.dtype!=np.int64 or np.max(np.abs(grid-x*scale))>.500001:
            raise ValueError('grid coordinates disagree with the selected models')
    n,L=x.shape[:2];d=max(.5,1.24*np.cbrt(L-15)-1.8) if a.protein else rna_scale(L)
    dhi=scale_upper(L,a.protein,10000);dfine=scale_upper(L,a.protein,FINE);dlo=d_lower(L,a.protein,FINE)
    ii,jj=np.triu_indices(n,1)
    tick=perf_counter()
    z=fit(x,x[:1],np.ones((1,L,1)))
    proposal=common_scores(z,ii,jj,d)
    trial=np.argsort(-proposal,kind='stable')[:min(a.starts,len(ii))]
    witness={}
    for k in trial:
        i,j=ii[k],jj[k]
        witness[k]=attained(x[i],x[j],fine[i],fine[j],d,dlo)
    best=max(val for val,_ in witness.values())
    seed_s=perf_counter()-tick;tick=perf_counter()
    rng=np.random.default_rng(SEED);m=np.stack([np.sort(rng.permutation(L)[:2*(L//2)].reshape(-1,2),axis=1) for _ in range(8)])
    edges,ids=np.unique(m.reshape(-1,2),axis=0,return_inverse=True)
    f=features(coarse,edges);lut=table(int(f.max()),dhi,8)
    cap=(1-best)*L*UNIT
    candidates=survivors(f,ii,jj,ids.reshape(m.shape[:2]),lut,cap.numerator//cap.denominator)
    first_s=perf_counter()-tick;tick=perf_counter()
    all_edges=full_edges(L);f=features(coarse,all_edges);lut=table(int(f.max()),dhi,8)
    kernel=np.zeros((L,L),np.int64);left,right=all_edges.T
    final={};via_sse=0;via_dense=0;via_split=0;flat=np.ones(L,np.int64)
    for k in candidates:
        i,j=ii[k],jj[k]
        w=lut[abs(f[i]-f[j])//8]
        kernel[left,right]=kernel[right,left]=w
        u,v=linear_sum_assignment(kernel,maximize=True)
        upper=1-Fraction(int(kernel[u,v].sum(dtype=np.int64)),2*L*UNIT)
        if upper<best:via_dense+=1;continue
        # Subadditivity of z/(1+z) bounds the all-site loss by the optimal
        # whole-trace SSE, conservatively estimated on the original coordinates.
        E=weighted_floor(fine[i],fine[j],flat)
        upper=min(upper,1-Fraction(E,L*(dfine*dfine+E)))
        if upper<best:via_sse+=1;continue
        # Every pose also has to fit both interleaved halves. Each half may
        # use its own optimal SSE in an upper bound since their sites are disjoint.
        split_loss=Fraction(0)
        for offset in range(2):
            sites=slice(offset,None,2)
            E=weighted_floor(fine[i,sites],fine[j,sites],flat[sites])
            split_loss+=Fraction(E,dfine*dfine+E)
        upper=min(upper,1-split_loss/L)
        if upper<best:via_split+=1;continue
        if k not in witness:witness[k]=attained(x[i],x[j],fine[i],fine[j],d,dlo)
        lo,pose=witness[k]
        if lo>upper:raise ValueError('inverted proof')
        final[k]=(lo,upper,pose)
    new_best=max(v[0] for v in final.values())
    contenders=[k for k,v in final.items() if v[1]>=new_best]
    with a.out.open('x') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('i j model_i model_j lower_num lower_den upper_num upper_den possible_winner qx qy qz qw tx ty tz'.split())
        for k,(lo,upper,pose) in sorted(final.items(),key=lambda kv:-kv[1][0]):
            i,j=ii[k],jj[k]
            out.writerow([i,j,rows[i]['archive_identifier'],rows[j]['archive_identifier'],
                          lo.numerator,lo.denominator,upper.numerator,upper.denominator,int(k in contenders),*pose])
    with a.out.with_suffix('.summary.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('models sites pairs seed_poses seed_lower fixed_survivors dense_exclusions sse_exclusions split_sse_exclusions contenders best_lower seed_seconds first_screen_seconds final_seconds'.split())
        w.writerow([n,L,len(ii),len(trial),float(best),len(candidates),via_dense,via_sse,via_split,len(contenders),float(new_best),seed_s,first_s,perf_counter()-tick])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pool','grid','roster','out'):p.add_argument(name,type=Path)
    p.add_argument('--starts',type=int,default=32);p.add_argument('--protein',action='store_true')
    run(p.parse_args())
