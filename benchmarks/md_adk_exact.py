"""Complete or bound high-TM-score decisions on the 98 deposited AdK-DIMS frames."""
import argparse
import csv
import ctypes
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.md_adk_source import DYADIC,direct_trace,scale_interval
from benchmarks.md_common_quartet import matrix
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import SEED


CUTOFFS=(95,90,80)
SCORE_UNIT=10**12
SCALE_UNIT=10**10
GRID_UNIT=100000
RAW_SCORES=Path('results/extended_study/adk_graph.csv.gz')


def lower(x,y,q,shift,shift_den,dlo):
    norm,rot=matrix(q)
    residual=(x@rot-y*norm)*shift_den+np.asarray(shift,dtype=object)*(DYADIC*norm)
    square=(residual*residual).sum(axis=1)
    factor=(dlo*DYADIC*norm*shift_den)**2
    total=sum((SCORE_UNIT*factor)//(factor+SCALE_UNIT**2*s) for s in square)
    return total,len(x)*SCORE_UNIT


def trial_pose(x,y,prior_q,prior_t,d):
    n=len(x)
    norm,mat=matrix(prior_q)
    old=mat.astype(float)/float(norm)
    sq=((x@old+prior_t-y)/d)**2
    res=1/(1+sq.sum(axis=1))
    weights=[res**2,np.ones(n)]
    for width in (n//4,n//2,3*n//4):
        weights.extend((np.arange(n)>=k)&(np.arange(n)<k+width) for k in np.linspace(0,n-width,5,dtype=int))
    weights=np.stack(weights)
    best=float(res.mean()),old,prior_t
    previous=np.full(len(weights),-np.inf)
    for _ in range(65):
        rot,trans=poses(x,y,weights)
        delta=(x@rot+trans[:,None,:]-y)/d
        score=1/(1+np.einsum('gli,gli->gl',delta,delta))
        mean=score.mean(axis=1)
        k=int(mean.argmax())
        if mean[k]>best[0]:
            best=float(mean[k]),rot[k],trans[k]
        active=mean>previous+1e-13
        if not active.any():
            break
        weights=score[active]**2
        previous=mean[active]
    return best


def prepare(folder,cache,output):
    t0=perf_counter()
    coords,raw,metadata=direct_trace(folder,cache)
    dlo,dhi=scale_interval(SCALE_UNIT)
    metadata.update(d_lower_num=dlo,d_upper_num=dhi,d_den=SCALE_UNIT)
    d=(dlo+dhi)/(2*SCALE_UNIT)
    with gzip.open(RAW_SCORES,'rt') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=4753 or len({(int(r['i']),int(r['j'])) for r in rows})!=4753:
        raise ArithmeticError('Incomplete starting AdK roster')
    secs=[0.,0.]
    fields=('i','j','rmsd','upper_num','upper_den','prior_lower_num','prior_lower_den','replayed_prior_lower_num',
            'lower_num','lower_den','qx','qy','qz','qw','tx','ty','tz','translation_den')
    with gzip.open(output/'adk_source_scores.csv.gz','wt') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(fields)
        for r in rows:
            i,j=int(r['i']),int(r['j'])
            q=tuple(int(r[k]) for k in ('qx','qy','qz','qw'))
            shift=tuple(int(r[k]) for k in ('tx','ty','tz'))
            shift_den=10000
            tick=perf_counter()
            num,den=lower(raw[i],raw[j],q,shift,shift_den,dlo)
            old_num,old_den=int(r['lower_num']),int(r['lower_den'])
            if num*old_den<old_num*den:
                raise ArithmeticError('Higher-precision witness weaker than prior coarse bound')
            replayed=num
            up,ud=int(r['upper_num']),int(r['upper_den'])
            secs[0]+=perf_counter()-tick
            if any(100*num<t*den and 100*up>=t*ud for t in CUTOFFS):
                tick=perf_counter()
                _,rot,tr=trial_pose(coords[i],coords[j],q,np.array(shift)/shift_den,d)
                alt_q=tuple(map(int,np.rint(Rotation.from_matrix(rot).as_quat()*10**10)))
                alt_shift=tuple(map(int,np.rint(tr*10**8)))
                new,_=lower(raw[i],raw[j],alt_q,alt_shift,10**8,dlo)
                if new>num:
                    num,q,shift,shift_den=new,alt_q,alt_shift,10**8
                secs[1]+=perf_counter()-tick
            if num*ud>up*den:
                raise ArithmeticError('Pose contradicts a certified upper')
            writer.writerow((i,j,r['rmsd'],up,ud,old_num,old_den,replayed,num,den,*q,*shift,shift_den))
    metadata.update(prior_pose_replay_s=secs[0],additional_pose_s=secs[1],total_s=perf_counter()-t0)
    (output/'adk_source.json').write_text(json.dumps(metadata,indent=2)+'\n')


def oriented_grid(raw,r,units):
    q=tuple(map(int,np.rint(Rotation.from_matrix(r).as_quat()*10**10)))
    n,m=matrix(q)
    centered=len(raw)*raw-raw.sum(axis=0)
    den=len(raw)*DYADIC*n
    numer=(centered@m)*units
    quotient,rem=np.divmod(numer,den) if numer.dtype!=object else (numer//den,numer%den)
    nearest=quotient+(2*rem>den)+((2*rem==den)&(quotient%2==1))
    return np.ascontiguousarray(nearest,dtype=np.int64)


def cover(folder,cache,source,library,output,threshold,nodes,depth,mode,prior,sample):
    start=perf_counter()
    coords,raw,_=direct_trace(folder,cache)
    dlo,dhi=scale_interval(GRID_UNIT)
    d=(dlo+dhi)/(2*GRID_UNIT)
    skip=set()
    for p in prior:
        with p.open() as f:
            for r in csv.DictReader(f):
                if int(r['tau'])<=threshold and int(r['rejected']):
                    skip.add((int(r['i']),int(r['j'])))
    with gzip.open(source,'rt') as f:
        rows=[r for r in csv.DictReader(f) if
              100*int(r['lower_num'])<threshold*int(r['lower_den']) and
              100*int(r['upper_num'])>=threshold*int(r['upper_den']) and
              (int(r['i']),int(r['j'])) not in skip]
    if sample and len(rows)>sample:
        which=np.sort(np.random.default_rng(SEED).choice(len(rows),sample,replace=False))
        rows=[rows[k] for k in which]
    func=ctypes.CDLL(str(library.resolve())).rigid_reject_weighted_at
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    func.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,
                   ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,ctypes.c_int64]
    func.restype=ctypes.c_int
    interior=Rotation.from_quat([3,5,7,19]).as_matrix()
    y_cache={}
    clock_prep=clock_rigid=0.
    with output.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('i','j','tau','rejected','cap','depth','mode','units_per_A','d_upper_ticks','rotations',
                    'translations','deepest','preparation_s','cover_s'))
        for r in rows:
            tick=perf_counter()
            i,j=int(r['i']),int(r['j'])
            q=tuple(int(r[k]) for k in ('qx','qy','qz','qw'))
            norm,mat=matrix(q)
            rot=mat.astype(float)/float(norm)
            trans=np.array([int(r[k]) for k in ('tx','ty','tz')])/int(r['translation_den'])
            sq=np.square((coords[i]@rot+trans-coords[j])/d).sum(axis=1)
            weight=np.ascontiguousarray(np.rint(1024/(1+sq)**2),dtype=np.int64)
            if j not in y_cache:
                _,_,axes=np.linalg.svd(coords[j]-coords[j].mean(axis=0),full_matrices=False)
                basis=axes.T.copy()
                if np.linalg.det(basis)<0:
                    basis[:,-1]*=-1
                y_cache[j]=basis,oriented_grid(raw[j],basis,GRID_UNIT)
            basis,y=y_cache[j]
            x=oriented_grid(raw[i],rot@basis@interior,GRID_UNIT)
            floor=min(2**62,weighted_floor(x,y,weight))
            prep=perf_counter()-tick; clock_prep+=prep
            tick=perf_counter()
            stats=np.zeros(4,dtype=np.int64)
            status=func(x,y,len(x),dhi,nodes,depth,stats,threshold,100,mode,weight,floor)
            elapsed=perf_counter()-tick; clock_rigid+=elapsed
            if status not in (0,1):
                raise ValueError('AdK pair exceeds the rigid cover range')
            w.writerow((i,j,threshold,status,nodes,depth,mode,GRID_UNIT,dhi,*stats[:2],stats[3],prep,elapsed))
            f.flush()
    print('cutoff, pair count, prep, cover, total:',threshold,len(rows),clock_prep,clock_rigid,perf_counter()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    s=sub.add_parser('prepare')
    for k in ('folder','cache','output'):s.add_argument(k,type=Path)
    s=sub.add_parser('cover')
    for k in ('folder','cache','source','library','output'):s.add_argument(k,type=Path)
    s.add_argument('--tau',type=int,choices=CUTOFFS,required=True)
    s.add_argument('--nodes',type=int,default=5000)
    s.add_argument('--depth',type=int,default=23)
    s.add_argument('--mode',type=int,default=4)
    s.add_argument('--prior',type=Path,nargs='*',default=[])
    s.add_argument('--sample',type=int)
    args=p.parse_args()
    if args.action=='prepare':
        prepare(args.folder,args.cache,args.output)
    else:
        cover(args.folder,args.cache,args.source,args.library,args.output,args.tau,args.nodes,args.depth,args.mode,args.prior,args.sample)
