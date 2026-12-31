"""Find the optimal TM-score and RMSD pairs in complete fixed-C-alpha pools."""
import argparse
import csv
import hashlib
import re
import tarfile
from collections import defaultdict
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from benchmarks.adk_threshold_graph import load as load_adk
from benchmarks.casp16_consensus_controls import proper_key
from benchmarks.closest_leverage import conditional_upper
from benchmarks.closest_pool import attained,common_scores,survivors
from benchmarks.fractional_certified import features,table
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_positive_audit import FINE,d_lower,quantize
from benchmarks.fractional_quantized import GRID,UNIT,scale_upper
from benchmarks.fractional_source_grids import check_archive
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import SEED,fit


def protein_source(pool,archive):
    check_archive('T1284',archive)
    with np.load(pool) as z:
        names=z['names'];x=z['coords']
    ids={s:i for i,s in enumerate(names)}
    if len(ids)!=len(names):raise ValueError('duplicate cache identifiers')
    ticks=np.empty(x.shape,np.int64)
    seen=set();site_ids=None
    with tarfile.open(archive,'r|gz') as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith('.pdb'):continue
            i=ids[entry.name]
            if i in seen:raise ValueError('duplicate archive member')
            seen.add(i)
            lines=tar.extractfile(entry).read().splitlines()
            atoms=[line for line in lines if line.startswith(b'ATOM  ') and line[12:16].strip()==b'CA']
            # Check the signed three-decimal PDB fields before integer conversion.
            values=[[line[k:k+8].strip() for k in (30,38,46)] for line in atoms]
            if any(len(v.split(b'.')[-1])!=3 or b'.' not in v for row in values for v in row):
                raise ValueError('unexpected PDB precision')
            ticks[i]=[[int(v.replace(b'.',b'')) for v in row] for row in values]
            if site_ids is None:site_ids=[v[21:27] for v in atoms]
            if [v[21:27] for v in atoms]!=site_ids:raise ValueError('residue identifiers differ')
    if len(seen)!=len(names) or np.abs(ticks).max()>500000:raise ValueError('archive roster or coordinate extent')
    np.testing.assert_array_equal(ticks/1000,x)
    return list(names),x,ticks*10,ticks*1000,ticks


def geometry_groups(grid):
    # Store a digest as an index, checking the full exact integer tuple on a hit.
    buckets=defaultdict(list);groups=[]
    for i,model in enumerate(grid):
        key=proper_key(model)
        digest=hashlib.sha256(','.join(map(str,key)).encode()).digest()
        for g in buckets[digest]:
            if key==proper_key(grid[groups[g][0]]):
                groups[g].append(i);break
        else:
            buckets[digest].append(len(groups));groups.append([i])
    return groups


@njit(cache=True)
def rmsd_survivors(f,ii,jj,match,twice_budget):
    keep=np.ones(len(ii),np.bool_)
    for k in range(len(ii)):
        for row in match:
            accum=0
            for e in row:
                gap=max(0,abs(f[ii[k],e]-f[jj[k],e])-5)
                accum+=gap*gap
                if accum>twice_budget:
                    keep[k]=False
                    break
            if not keep[k]:break
    return np.flatnonzero(keep)


def rmsd_pose(x,y,fx,fy):
    r,t=poses(x,y,np.ones((1,len(x))))
    q,trans=quantize(r[0],t[0],FINE,10**8)
    a,b,c,w=map(int,q)
    norm=a*a+b*b+c*c+w*w
    M=np.array([[norm-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                [2*(a*b+c*w),norm-2*(a*a+c*c),2*(b*c-a*w)],
                [2*(a*c-b*w),2*(b*c+a*w),norm-2*(a*a+b*b)]],dtype=object)
    residual=fx.astype(object)@M+(trans.astype(object)-fy.astype(object))*norm
    # Independent endpoint rounding can enlarge each raw residual by sqrt(3) ticks.
    upper=sum((isqrt(int(v@v))//norm+3)**2 for v in residual)
    return upper,[*q,*trans]


def compare(names,x,coarse,fine,groups,prefix,min_lag=1,different_model=False):
    start=perf_counter()
    indices=[g[0] for g in groups]
    x,coarse,fine=x[indices],coarse[indices],fine[indices]
    n,L=x.shape[:2]
    d=max(.5,1.24*np.cbrt(L-15)-1.8)
    dlo=d_lower(L,True,FINE);dhi=scale_upper(L,True,FINE);dc=scale_upper(L,True,GRID)
    if min_lag<1 or min_lag>=n:raise ValueError('frame lag outside pool')
    if min_lag>1 and len(groups)!=len(names):raise ValueError('lag analysis requires original frame identifiers')
    labels=np.zeros(n,int)
    if different_model:
        matches=[re.fullmatch(r'.*/(?:afm|cf)_.+_model_([1-5])_ptm_pred_([0-9]+)\.pdb',names[i]) for i in indices]
        if not all(matches):raise ValueError('unsupported configuration name')
        labels=np.array([int(m[1]) for m in matches])
    def allowed(ii,jj):
        ok=jj-ii>=min_lag
        if different_model:ok &= labels[ii]!=labels[jj]
        return ok
    aligned=fit(x,x[:1],np.ones((1,L,1)))
    rng=np.random.default_rng(SEED)
    projections=aligned.reshape(n,-1)@rng.normal(size=(3*L,12))
    _,nbrs=cKDTree(projections).query(projections,k=min(12,n))
    proposals=np.unique(np.sort(np.column_stack((np.repeat(np.arange(n),nbrs.shape[1]),nbrs.ravel())),axis=1),axis=0)
    proposals=proposals[proposals[:,0]!=proposals[:,1]]
    if n<=200:
        proposals=np.column_stack(np.triu_indices(n,1))
    proposals=proposals[allowed(*proposals.T)]
    if not len(proposals):raise ValueError('no eligible seed proposals')
    heuristic=common_scores(aligned,*proposals.T,d)
    seeds=proposals[np.argsort(-heuristic,kind='stable')[:32]]
    tm_poses={};rms_poses={}
    for i,j in seeds:
        tm_poses[i,j]=attained(x[i],x[j],fine[i],fine[j],d,dlo)
        rms_poses[i,j]=rmsd_pose(x[i],x[j],fine[i],fine[j])
    best=max(lo for lo,_ in tm_poses.values())
    rbest=min(hi for hi,_ in rms_poses.values())  # raw SSE in fine ticks squared
    m=np.stack([np.sort(rng.permutation(L)[:2*(L//2)].reshape(-1,2),axis=1) for _ in range(8)])
    edges,ids=np.unique(m.reshape(-1,2),axis=0,return_inverse=True)
    match=ids.reshape(m.shape[:2])
    f=features(coarse,edges);lookup=table(int(f.max()),dc,8)
    budget=(1-best)*L*UNIT
    tm_candidates=[];rms_candidates=[]
    pair_count=0
    for begin in range(0,n-1,32):
        ranges=[np.arange(i+1,n,dtype=np.int64) for i in range(begin,min(begin+32,n-1))]
        ii=np.repeat(np.arange(begin,begin+len(ranges)),list(map(len,ranges)))
        jj=np.concatenate(ranges)
        ok=allowed(ii,jj)
        ii,jj=ii[ok],jj[ok]
        tk=survivors(f,ii,jj,match,lookup,budget.numerator//budget.denominator)
        rk=rmsd_survivors(f,ii,jj,match,2*rbest*GRID**2//FINE**2)
        pair_count+=len(ii)
        tm_candidates.extend(zip(ii[tk],jj[tk]));rms_candidates.extend(zip(ii[rk],jj[rk]))
    if different_model:
        expected=sum(np.count_nonzero(labels[i+min_lag:]!=labels[i]) for i in range(n))
    else:expected=(n-min_lag)*(n-min_lag+1)//2
    assert pair_count==expected
    screened=perf_counter()
    all_edges=full_edges(L)
    f=features(coarse,all_edges);lookup=table(int(f.max()),dc,8)
    kernel=np.zeros((L,L),np.int64);left,right=all_edges.T
    flat=np.ones(L,np.int64)
    rms_kept={};tm_kept={};counts=defaultdict(int)
    for i,j in rms_candidates:
        lower=weighted_floor(fine[i],fine[j],flat)
        if lower>rbest:continue
        if (i,j) not in rms_poses:rms_poses[i,j]=rmsd_pose(x[i],x[j],fine[i],fine[j])
        upper,pose=rms_poses[i,j]
        assert lower<=upper
        rms_kept[i,j]=(lower,upper,pose)
    for i,j in tm_candidates:
        w=lookup[np.abs(f[i]-f[j])//8]
        kernel[left,right]=kernel[right,left]=w
        rows,cols=linear_sum_assignment(kernel,maximize=True)
        upper=1-Fraction(int(kernel[rows,cols].sum()),2*L*UNIT)
        if upper<best:counts['dense']+=1;continue
        # Evaluate multiple independently valid partitions, with singleton
        # residue indexing fixed across all models and all candidate pairs.
        for k in [1,2,3,4]:
            loss=Fraction()
            for a in range(k):
                u=slice(a,None,k)
                E=weighted_floor(fine[i,u],fine[j,u],flat[u])
                loss+=Fraction(E,E+dhi*dhi)
            upper=min(upper,1-loss/L)
            if upper<best:
                counts['SSE']+=1;break
        if upper<best:continue
        if 0<(1-best)*L<L:
            conditional=conditional_upper(fine[i],fine[j],dlo,dhi,best)
            if conditional is None or conditional<best:counts['affine']+=1;continue
            # Below the conditional threshold the score is already bounded by best.
            upper=min(upper,conditional)
        if (i,j) not in tm_poses:tm_poses[i,j]=attained(x[i],x[j],fine[i],fine[j],d,dlo)
        lower,pose=tm_poses[i,j]
        assert lower<=upper
        tm_kept[i,j]=(lower,upper,pose)
    best=max(lo for lo,hi,pose in tm_kept.values())
    rbest=min(hi for lo,hi,pose in rms_kept.values())
    with prefix.with_suffix('.pairs.csv').open('x') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow('metric i j model_i model_j lower_num lower_den upper_num upper_den possible_optimum qx qy qz qw tx ty tz'.split())
        for metric,kept in [('TM',tm_kept),('RMSD_squared_Angstrom2',rms_kept)]:
            for (i,j),(lo,hi,pose) in kept.items():
                possible=hi>=best if metric=='TM' else lo<=rbest
                if metric!='TM':lo,hi=Fraction(lo,L*FINE**2),Fraction(hi,L*FINE**2)
                p,q=indices[i],indices[j]
                writer.writerow([metric,p,q,names[p],names[q],lo.numerator,lo.denominator,hi.numerator,hi.denominator,int(possible),*pose])
    with prefix.with_suffix('.summary.csv').open('x') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow('models geometries exact_congruent_pairs distinct_geometry_pairs sites seed_pairs tm_fixed_survivors tm_dense_exclusions tm_sse_exclusions tm_affine_exclusions tm_contenders rmsd_fixed_survivors rmsd_contenders seed_and_screen_seconds final_seconds'.split())
        writer.writerow([len(names),n,sum(len(g)*(len(g)-1)//2 for g in groups),pair_count,L,len(seeds),len(tm_candidates),counts['dense'],counts['SSE'],counts['affine'],sum(hi>=best for lo,hi,p in tm_kept.values()),len(rms_candidates),sum(lo<=rbest for lo,hi,p in rms_kept.values()),screened-start,perf_counter()-screened])


def run(a):
    if a.archive is None:
        x,coarse=load_adk(a.pool);names=[f'frame_{i}' for i in range(len(x))]
        fine=np.rint(x*FINE).astype(np.int64)
        # The exact binary denominators are powers of two, so the maximum is
        # a shared scale. Conversion via float64 remains exact before the cast.
        scale=max(float(v).as_integer_ratio()[1] for v in x.ravel())
        if np.max(np.abs(x))*scale>=2**62:raise ValueError('dyadic integer range')
        exact=(x*scale).astype(np.int64)
    else:
        names,x,coarse,fine,exact=protein_source(a.pool,a.archive)
    if a.roster:
        with a.roster.open() as f:rows=list(csv.DictReader(f))
        selected=[int(r['cache_index']) for r in rows]
        if [names[i] for i in selected]!=[r['archive_identifier'] for r in rows]:raise ValueError('roster mismatch')
        names=[names[i] for i in selected]
        x,coarse,fine,exact=x[selected],coarse[selected],fine[selected],exact[selected]
    groups=geometry_groups(exact)
    with a.prefix.with_suffix('.ties.csv').open('x') as stream:
        out=csv.writer(stream,lineterminator='\n');out.writerow(['representative','member','identifier'])
        for group in groups:
            if len(group)>1:out.writerows((group[0],i,names[i]) for i in group)
    compare(names,x,coarse,fine,groups,a.prefix,a.min_lag,a.different_model)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pool',type=Path);p.add_argument('prefix',type=Path)
    p.add_argument('--archive',type=Path);p.add_argument('--roster',type=Path)
    p.add_argument('--min-lag',type=int,default=1)
    p.add_argument('--different-model',action='store_true',help='require different numbered AlphaFold network models')
    run(p.parse_args())
