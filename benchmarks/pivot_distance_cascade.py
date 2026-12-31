"""Measure sparse distance-interval pivots before greedy screening and pairwise fitting."""
import argparse
import csv
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import process_time

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from benchmarks.certificate_audit import scale_interval
from benchmarks.fractional_quantized import UNIT, bound, scale_upper
from benchmarks.test_split import SEED, fit, rna_scale, sites
from benchmarks.threshold_kabsch import block_features, compile_exclusion, early_fit


@njit
def spoke_losses(features, pivot, dhi):
    n, length, width = features.shape
    losses = np.zeros(n, dtype=np.int64)
    for m in range(n):
        for start in range(0,length,width):
            size = min(width,length-start)
            free = np.ones(size,dtype=np.bool_)
            for u in range(size):
                if not free[u]:
                    continue
                best, mate = 0,-1
                for v in range(u+1,size):
                    diff = abs(features[m,start+u,v]-features[pivot,start+u,v])
                    if free[v] and diff>best:
                        best, mate = diff, v
                if mate>=0:
                    free[mate] = False
                    losses[m] += bound(best-5,dhi)
    return losses


def upper_distance_squared(grid, pivot, dlo):
    # Integer quaternion and translation define an actual rigid motion. Rounded
    # transformed grid and the two rounded input sites perturb its residual
    # by at most 3*sqrt(3)/2 grid cells, covered by floor(norm) + 4.
    mean = grid.mean(axis=1,keepdims=True)
    centered = grid-mean
    u,_,vt = np.linalg.svd(centered.transpose(0,2,1) @ centered[pivot])
    u[:,:,-1] *= np.where(np.linalg.det(u@vt)<0,-1.,1.)[:,None]
    rot = u@vt
    q = np.rint(1024*Rotation.from_matrix(rot).as_quat()).astype(np.int64)
    a,b,c,w = q.T
    norms = (q*q).sum(axis=1)
    matrices = np.stack([norms-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w),
                         2*(a*b+c*w),norms-2*(a*a+c*c),2*(b*c-a*w),
                         2*(a*c-b*w),2*(b*c+a*w),norms-2*(a*a+b*b)],axis=1).reshape(-1,3,3)
    trans = np.rint(mean[pivot]-mean@rot).astype(np.int64)
    if np.abs(grid).max()>=10**7 or norms.min()==0 or norms.max()>=2**21:
        raise OverflowError('outside verified grid and quaternion range')
    den = norms[:,None,None]
    aligned = (grid@matrices + den//2)//den + trans
    diff = aligned-grid[pivot]
    if np.abs(diff).max()>=10**8 or not 0<dlo<500000:
        raise OverflowError('outside verified residual and score range')
    sq = (diff*diff).sum(axis=-1)
    root = np.sqrt(sq).astype(np.int64)
    if np.any(root*root>sq) or np.any((root+1)**2<=sq):
        raise ArithmeticError('invalid integer square root')
    scores = UNIT*dlo*dlo//(dlo*dlo+(root+4)**2)
    loss = UNIT*grid.shape[1]-scores.sum(axis=1)
    loss[pivot] = 0
    return loss


SCALE = 10**7


def distance_ticks(value, den, upper):
    scaled = int(value)*SCALE*SCALE
    r = isqrt(scaled//den)
    return r+int(upper and r*r*den<scaled)


def metric_filter(grid, features, pivots, tau, i, j, dlo, dhi, stored=None, direct_only=False):
    _,length,_ = grid.shape
    den = UNIT*length
    delta = 1-tau
    radius_floor = distance_ticks(delta.numerator,delta.denominator,False)
    accept = np.zeros(len(i),dtype=bool)
    reject = accept.copy()
    direct = accept.copy()
    for pivot in pivots:
        if stored is not None:
            low,high = stored[pivot]
        else:
            low = np.array([distance_ticks(v,den,False) for v in spoke_losses(features,pivot,dhi)])
            high = np.array([distance_ticks(v,den,True) for v in upper_distance_squared(grid,pivot,dlo)])
        if np.any(low>high):
            raise ArithmeticError('inconsistent spoke interval')
        if direct_only:
            peers = np.delete(np.arange(len(grid)),pivot)
            a,b = np.minimum(peers,pivot),np.maximum(peers,pivot)
            ids = a*(2*len(grid)-a-1)//2+b-a-1
            accept[ids] |= high[peers] <= radius_floor
            reject[ids] |= low[peers] > radius_floor
            direct[ids] |= accept[ids] | reject[ids]
            continue
        near = high[i]+high[j]<=radius_floor
        far = np.maximum(low[i]-high[j],low[j]-high[i])>radius_floor
        direct |= ((i==pivot)|(j==pivot)) & (near|far)
        accept |= near
        reject |= far
    if np.any(accept&reject):
        raise ArithmeticError('inconsistent pivot decisions')
    return accept,reject,direct


def trial(xyz,grid,tau,num,exclude,protein=False,gate=False,stored=None,direct_only=False):
    start = process_time()
    n,L,_ = grid.shape
    i,j = np.triu_indices(n,1)
    rng = np.random.default_rng(SEED)
    center = rng.integers(n)
    posed = fit(xyz,xyz[center:center+1],np.ones((1,L,1)))
    features = block_features(grid,np.random.default_rng(SEED).permutation(L))
    if protein:
        d = max(0.5,1.24*np.cbrt(L-15)-1.8)
        dhi = scale_upper(L,True,10000)
        dlo = dhi-1
    else:
        d = rna_scale(L)
        dlo,dhi = scale_interval(L)
    limit = UNIT*L*(tau.denominator-tau.numerator)//tau.denominator
    before = process_time()
    if gate and num:
        # A policy-only preview from the placement already needed by the baseline.
        # Skipping this optional filter never decides a pair.
        hi = np.sqrt(np.maximum(0,1-sites(posed,xyz[center:center+1],d).mean(axis=1)))
        first,second = np.sort(np.delete(hi,center))[:2]
        radius = np.sqrt(float(1-tau))
        if first+second > radius and first+radius >= np.sqrt(.5):
            num = 0
    enabled = num
    others = rng.permutation(np.delete(np.arange(n),center))[:max(0,num-1)]
    pivots = [center,*others][:num]
    accept,reject,direct = metric_filter(grid,features,pivots,tau,i,j,dlo,dhi,stored,direct_only)
    pivot_cpu = process_time()-before
    n_acc,n_rej,n_direct = accept.sum(),reject.sum(),direct.sum()
    todo = np.flatnonzero(~(accept|reject))
    count = 0
    for start_idx in range(0,len(todo),64):
        ids = todo[start_idx:start_idx+64]
        accept[ids] = sites(posed[i[ids]],posed[j[ids]],d).mean(axis=1)>=float(tau)
        ids = ids[~accept[ids]]
        reject[ids] = exclude(features,i[ids],j[ids],dhi,limit)
        ids = ids[~reject[ids]]
        if len(ids):
            scores,_ = early_fit(xyz[i[ids]],xyz[j[ids]],d,float(tau))
            accept[ids] = scores>=float(tau)
            count += len(ids)
    return accept,reject,[n_acc,n_rej,n_direct,count,pivot_cpu,process_time()-start,enabled]


def load_adk_spokes(path):
    stored = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            pivot,frame = int(row['pivot']),int(row['frame'])
            if pivot not in stored:
                stored[pivot] = (np.full(98,-1),np.full(98,-1))
                for arr in stored[pivot]:
                    arr[pivot] = 0
            lower,upper = stored[pivot]
            for dest,side,up in ((lower,'upper',False),(upper,'lower',True)):
                den = int(row['score_'+side+'_den'])
                dest[frame] = distance_ticks(den-int(row['score_'+side+'_num']),den,up)
    if any(np.any(low<0) or np.any(low>high) for low,high in stored.values()):
        raise ValueError('incomplete or invalid stored pivot intervals')
    return stored


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--direct-control',action='store_true',help='compare four stored rows with and without third-structure inference')
    p.add_argument('--stored-spokes',type=Path,help='reuse the four archived AdK pivot rows (prepared-index timing)')
    p.add_argument('--adk',action='store_true',help='use all 98 AdK DIMS frames from the PSF/DCD directory')
    p.add_argument('--gate',action='store_true',help='compare no pivot with a gated single existing reference')
    p.add_argument('--protein',action='store_true',help='use a seeded subset of the T1284 PDB cache')
    p.add_argument('--models',type=int,default=500,help='T1284 subset size')
    p.add_argument('--tau',nargs='+',type=Fraction,default=[Fraction(4,5)])
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.repeats<1 or any(not 0<=t<=1 for t in args.tau):
        p.error('need repeats >=1 and tau between 0 and 1')
    if args.direct_control and not args.stored_spokes:
        p.error('--direct-control requires stored spokes')
    if args.stored_spokes and not args.adk:
        p.error('the stored rows correspond to AdK only')
    stored = load_adk_spokes(args.stored_spokes) if args.stored_spokes else None
    exclude=compile_exclusion()
    spoke_losses(np.zeros((2,2,2),np.int32),0,10000)
    with args.out.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target tau rep pivots pairs accept reject open added_accept added_reject pivot_accept pivot_reject direct_spoke fit_pairs pivot_cpu_s total_cpu_s enabled_pivots direct_only'.split())
        targets = ('AdK',) if args.adk else ('T1284',) if args.protein else ('7PTK','7PTL','7PTQ','7PTS','7QDU')
        for target in targets:
            if args.adk:
                from benchmarks.md_adk_source import direct_trace
                xyz,_,_ = direct_trace(args.cache)
                grid = np.rint(xyz*10000).astype(np.int64)
            elif args.protein:
                with np.load(args.cache) as src:
                    coords=src['coords']
                ids=np.sort(np.random.default_rng(1215).choice(len(coords),args.models,replace=False))
                xyz=coords[ids]
                grid=np.rint(xyz*10000).astype(np.int64)
                if not np.allclose(grid/10000,xyz,rtol=0,atol=1e-12):
                    raise ValueError('not on the expected PDB coordinate grid')
            else:
                with np.load(args.cache/(target+'.npz')) as src:
                    xyz,grid=src['xyz'],src['grid']
            for tau in args.tau:
                for rep in range(args.repeats):
                    order=np.roll([0,-4,4] if args.direct_control else [0,1] if args.gate else [0,1,4],rep)
                    runs={num:trial(xyz,grid,tau,abs(num),exclude,args.protein or args.adk,args.gate,stored,num<0) for num in order}
                    ba,br,_=runs[0]
                    for num,(a,r,stats) in runs.items():
                        if np.any(ba & ~a) or np.any(br & ~r) or np.any(a&r):
                            raise ArithmeticError('inconsistent pair identities')
                        w.writerow([target,str(tau),rep+1,abs(num),len(a),a.sum(),r.sum(),(~(a|r)).sum(),
                                    (a&~ba).sum(),(r&~br).sum(),*stats,int(num<0)])
                    f.flush()


if __name__=='__main__':
    main()
