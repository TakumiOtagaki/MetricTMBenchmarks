"""Classify fixed-correspondence pools at 0.8 without reference labels or external fits."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.certificate_audit import lower_bound
from benchmarks.fractional_certified import classify, warm
from benchmarks.fractional_inline import PoseChecks
from benchmarks.fractional_quantized import scale_upper
from benchmarks.remaining_poses import explore
from benchmarks.rigid_pilot import load_cutoff
from benchmarks.test_split import rna_scale
from benchmarks.score_box import ScoreBoxes,screen_states


def pool(arrays,seed,protein,fn,a,boxes=None,stationary=None,curvature=None,progress=None,pairs=None):
    coords=arrays['coords'];coarse=arrays['coarse'];medium=arrays['medium'];fine=arrays['fine']
    n,L=coords.shape[:2]
    if coords.shape!=(n,L,3) or any(v.shape!=coords.shape for v in (coarse,medium,fine)):
        raise ValueError('inconsistent coordinate grids')
    if min(n,L)<2 or np.max(np.abs(coords))>500 or not np.isfinite(coords).all():
        raise ValueError('unexpected trace input')
    states,_=classify(coords,coarse,seed,protein,'cascade',8,PoseChecks(fine),progress=progress,pairs=pairs)
    ii,jj=np.triu_indices(n,1) if pairs is None else pairs
    sources=np.array(['open']*len(states),dtype='<U20')
    sources[states==1]='initial_pose'
    sources[states==-1]='spacing'
    after_screen=int((states==0).sum());tick=perf_counter()
    scale=scale_upper(L,protein,10000)
    d=max(.5,1.24*np.cbrt(L-15)-1.8) if protein else rna_scale(L)
    if progress is not None and (a.multistart or boxes is not None):
        raise ValueError('progress is supported for the R2454 pipeline only')
    if a.multistart:
        for k in np.flatnonzero(states==0):
            i,j=ii[k],jj[k]
            val,r,t,_,_=explore(coords[i],coords[j],d,np.random.default_rng([seed,i,j]),24,32)
            if val>=.8:
                lo,_,_=lower_bound(coarse[i],coarse[j],r,t,max(1,scale-1))
                if 5*lo>=4*L*10**6:states[k]=1;sources[k]='extra_pose'
    pose_s=perf_counter()-tick;passes=[]
    box_tick=perf_counter();box_calls=box_nodes=0
    if boxes is not None:
        dropped,box_calls,box_nodes=screen_states(arrays,states,ii,jj,boxes,protein,a.box_nodes,a.box_max_sites)
        states[dropped]=-1
        sources[dropped]='score_box'
    box_log=(box_calls,box_nodes,int((sources=='score_box').sum()),perf_counter()-box_tick)
    start_rotation=perf_counter()
    visits=calls=0
    rotation_dropped=[]
    if a.rotation_kernels:
        from benchmarks.rotation_pool import screen
        rotation_dropped,calls,visits=screen(coarse,ii,jj,states,protein,a.rotation_kernels,
                                             a.rotation_nodes,a.rotation_depth,a.translation_splits,progress=progress)
        states[rotation_dropped]=-1
        sources[rotation_dropped]='rotated_edges'
    rotation_log=(calls,visits,len(rotation_dropped),perf_counter()-start_rotation)
    curvature_start=perf_counter()
    curvature_calls=curvature_exclusions=curvature_visits=0
    if curvature is not None and L<=a.curvature_max_sites:
        from benchmarks.curvature_catalogue import call
        dhi=scale_upper(L,protein,100000)
        for k in np.flatnonzero(states==0):
            label,nodes,_,_=call(curvature,medium[ii[k]],medium[jj[k]],dhi,dhi-1,a.curvature_nodes)
            curvature_calls+=1
            curvature_visits+=nodes
            if label=='R':
                states[k]=-1
                sources[k]='curvature'
                curvature_exclusions+=1
                if progress is not None:
                    progress('curvature', 0, 1)
    curvature_log=(curvature_calls,curvature_visits,curvature_exclusions,perf_counter()-curvature_start)
    before=perf_counter()
    calls=rotations=translations=excluded=0
    if stationary is not None:
        calls=int((states==0).sum())
        rejected,rotations,translations=stationary.query_pool(arrays,states,ii,jj,d,protein,a.stationary_nodes,a.stationary_depth,progress=progress)
        states[rejected]=-1
        sources[rejected]='stationary'
        excluded=len(rejected)
    stationary_log=(calls,rotations,translations,excluded,perf_counter()-before)
    for grid,units,nodes,depth in ((coarse,10000,a.nodes,a.coarse_depth),(medium,100000,a.fine_nodes,a.fine_depth)):
        start=perf_counter();attempts=0;rotations=0
        dhi=scale_upper(L,protein,units)
        if dhi>1000000:  # Library arithmetic contract. Keep remaining pairs open.
            passes.append((0,0,0.));continue
        centers=(grid.min(axis=1)+grid.max(axis=1))//2
        xyz=np.ascontiguousarray(grid-centers[:,None,:],dtype=np.int64)
        if np.max(np.abs(xyz))>10000000:
            passes.append((0,0,0.));continue
        for k in np.flatnonzero(states==0):
            attempts+=1
            stats=np.zeros(4,dtype=np.int64)
            v=fn(xyz[ii[k]],xyz[jj[k]],L,dhi,nodes,depth,stats,4,5,a.mode)
            if v<0:raise ValueError('outside rigid-cover input limits')
            rotations+=int(stats[0])
            if v:
                states[k]=-1;sources[k]=f'cover_{units}'
                if progress is not None:
                    progress(f'cover_{units}', 0, 1)
        passes.append((attempts,rotations,perf_counter()-start))
    if getattr(a,'exact',False) and np.any(states==0):
        from benchmarks.exact_fallback import resolve_open
        resolve_open(arrays['decimals'],ii,jj,states,sources,protein,a.exact_timeout_ms)
    return ii,jj,states,sources,after_screen,pose_s,passes,box_log,stationary_log,rotation_log,curvature_log


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('library',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--nodes',type=int,default=10000);p.add_argument('--fine-nodes',type=int,default=300000)
    p.add_argument('--coarse-depth',type=int,choices=range(26),default=16)
    p.add_argument('--fine-depth',type=int,choices=range(26),default=25)
    p.add_argument('--mode',type=int,choices=range(5),default=2)
    p.add_argument('--multistart',action='store_true')
    p.add_argument('--score-boxes',type=Path)
    p.add_argument('--box-nodes',type=int,default=1024)
    p.add_argument('--box-max-sites',type=int,choices=range(1,65),default=32)
    p.add_argument('--stationary',type=Path,help='Absolute cutoff cover for the retained source decimals')
    p.add_argument('--stationary-nodes',type=int,default=8000)
    p.add_argument('--stationary-depth',type=int,choices=range(26),default=19)
    p.add_argument('--rotation-kernels',type=Path)
    p.add_argument('--rotation-nodes',type=int,default=1500)
    p.add_argument('--rotation-depth',type=int,default=9)
    p.add_argument('--translation-splits',type=int,default=1)
    p.add_argument('--curvature',type=Path,help='Source-enclosed site-weight cutoff library')
    p.add_argument('--curvature-nodes',type=int,default=256)
    p.add_argument('--curvature-max-sites',type=int,choices=range(1,193),default=192)
    p.add_argument('--exact',action='store_true',
                   help='Use Z3 on undecided pairs from original decimals after geometric screening')
    p.add_argument('--exact-timeout-ms',type=int,default=0,
                   help='Solver time limit per pair in ms (0 requests unlimited time)')
    a=p.parse_args()
    if not 0 <= a.exact_timeout_ms < 2**32 or (a.exact_timeout_ms and not a.exact):
        p.error('use --exact with a nonnegative 32-bit timeout')
    if a.exact:
        from importlib.util import find_spec
        if find_spec('z3') is None:
            p.error('--exact requires the optional z3-solver package')
        with (a.data/'manifest.csv').open() as manifest:
            for row in csv.DictReader(manifest):
                with np.load(a.data/row['file']) as source:
                    if 'decimals' not in source:
                        p.error('--exact requires prepare_exact --preserve-decimals')

    curvature=None
    if a.curvature:
        from benchmarks.curvature_benchmark import load_kernel
        curvature=load_kernel(a.curvature)
    a.out.mkdir(exist_ok=False,parents=True);fn=load_cutoff(a.library)
    boxes=ScoreBoxes(a.score_boxes) if a.score_boxes else None
    stationary=None
    if a.stationary:
        from benchmarks.stationary_cover import StationaryCover
        stationary=StationaryCover(a.stationary)
    warm()  # Other specialization and all per-target preprocessing remain on the stopwatch.
    with (a.data/'manifest.csv').open() as source,(a.out/'pairs.csv').open('x') as dest,(a.out/'timings.csv').open('x') as times:
        out=csv.writer(dest,lineterminator='\n');log=csv.writer(times,lineterminator='\n')
        out.writerow('target i j label proof_stage'.split())
        log.writerow('target models sites pairs screen_open extra_pose_s coarse_calls coarse_rotations coarse_s fine_calls fine_rotations fine_s A R U elapsed_s box_calls box_nodes box_exclusions box_seconds stationary_calls stationary_rotations stationary_translations stationary_exclusions stationary_s rotated_calls rotated_visits rotated_exclusions rotated_s curvature_calls curvature_nodes curvature_exclusions curvature_s'.split())
        for row in csv.DictReader(source):
            t=row['target'];start=perf_counter()
            with np.load(a.data/row['file']) as arrays:
                ii,jj,states,stages,unknown,pose,passes,box_log,stationary_log,rotation_log,curvature_log=pool(arrays,int(row['seed']),row['molecule']=='protein',fn,a,boxes,stationary,curvature)
            labels=np.where(states==1,'A',np.where(states==-1,'R','U'))
            out.writerows((t,i,j,label,stage) for i,j,label,stage in zip(ii,jj,labels,stages))
            dest.flush();total=perf_counter()-start
            log.writerow([t,row['models'],row['sites'],len(ii),unknown,pose,*passes[0],*passes[1],
                          *(int((labels==k).sum()) for k in 'ARU'),total,*box_log,*stationary_log,*rotation_log,*curvature_log]);times.flush()


if __name__=='__main__':main()
