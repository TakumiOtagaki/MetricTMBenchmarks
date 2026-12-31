"""Five-start controls using perturbed full-chain fits on frozen RNA pairs."""
import argparse
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from benchmarks.certificate_audit import scale_interval
from benchmarks.cif_trace import read_trace
from benchmarks.long_rna_pools import load_pool
from benchmarks.test_split import fit, sites, rna_scale


def trajectory(task):
    x,y,pose,d,steps = task
    begin=process_time()
    values=sites(pose,y,d)
    best=values.mean(axis=1)
    saved=pose.copy()
    for iteration in range(1,steps+1):
        pose=fit(x,y,values[:,:,None]**2)
        values=sites(pose,y,d)
        score=values.mean(axis=1)
        improved=score>best
        saved[improved]=pose[improved]
        best=np.maximum(best,score)
        if iteration==10:
            at10=best.copy()
    return at10,best,saved,process_time()-begin


def random_poses(base,rng,d,degrees,shift):
    n=len(base)
    center=base.mean(axis=1,keepdims=True)
    result=[base]
    for _ in range(4):
        axes=rng.normal(size=(n,3))
        axes/=np.linalg.norm(axes,axis=1)[:,None]
        angle=rng.uniform(0,np.deg2rad(degrees),size=(n,1))
        rotation=Rotation.from_rotvec(axes*angle).as_matrix()
        direction=rng.normal(size=(n,3))
        direction/=np.linalg.norm(direction,axis=1)[:,None]
        delta=direction*rng.uniform(0,shift*d,size=(n,1))
        result.append((base-center)@rotation+center+delta[:,None,:])
    return result


def upper(placed,target,d):
    units=10**8
    count=0
    for point,row in zip(placed,target):
        sq=sum((Fraction(float(v))-w)**2 for v,w in zip(point,row))
        count+=(units*d*d)//(d*d+sq)
    return Fraction(count,len(target)*units)+Fraction(1,units)


def main(data,extracted,folder):
    prior=folder.parent
    folder.mkdir(exist_ok=True,parents=True)
    with gzip.open(prior/'distribution/verified-all.csv.gz','rt') as f:
        proofs={(r['target'],int(r['i']),int(r['j'])):r for r in csv.DictReader(f)}
    sample=[]
    for path in [prior/'sample.csv',prior/'medium/sample.csv']:
        with path.open() as f:
            sample.extend(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=5) as pool, (folder/'pairs.csv').open('w') as f, (folder/'timing.csv').open('w') as times:
        out=csv.writer(f,lineterminator='\n'); timer=csv.writer(times,lineterminator='\n')
        out.writerow('target i j degrees max_shift_d full10 full2000 jitter5_10 jitter5_2000 best_of_full_and_half10 half_gain_floor_vs_jitter5'.split())
        timer.writerow('target degrees iterations wall_s sum_worker_cpu_s full_worker_cpu_s'.split())
        for idx,t in enumerate(sorted({r['target'] for r in sample})):
            xyz,manifest=load_pool(data,extracted,t)
            rows=[r for r in sample if r['target']==t]
            a,b=np.array([(int(r['i']),int(r['j'])) for r in rows]).T
            x,y=xyz[a],xyz[b]
            L=x.shape[1]; d=rna_scale(L)
            base=fit(x,y,np.ones((1,L,1)))
            seq=''.join((data/'RNA3D_decoys/level1/fasta'/f'{t}.fasta').read_text().splitlines()[1:])
            files={r[1]:r[2] for r in reversed(manifest)}
            targets={i:[[Fraction(v) for v in row] for row in read_trace((extracted/files[i]).read_bytes(),seq)[1]] for i in set(b)}
            dhi=Fraction(scale_interval(L)[1],10000)
            for degrees,shift in [(10,.5),(60,2)]:
                poses=random_poses(base,np.random.default_rng([20261216,idx]),d,degrees,shift)
                start=perf_counter()
                results=list(pool.map(trajectory,[(x,y,z,d,2000) for z in poses]))
                timer.writerow([t,degrees,2000,perf_counter()-start,sum(r[3] for r in results),results[0][3]])
                ten=np.max([r[0] for r in results],axis=0)
                all_best=np.stack([r[1] for r in results])
                winners=all_best.argmax(axis=0)
                for k,r in enumerate(rows):
                    prev=proofs[(t,a[k],b[k])]
                    if abs(results[0][1][k]-float(prev['full2000']))>1e-8:
                        raise ValueError('baseline mismatch')
                    gain=Fraction(prev['half_pose_floor'])-upper(results[winners[k]][2][k],targets[b[k]],dhi)
                    out.writerow([t,a[k],b[k],degrees,shift,r['full10'],prev['full2000'],ten[k],all_best[winners[k],k],max(float(r['full10']),float(r['best_half10'])),gain])
                f.flush(); times.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','extracted','folder'):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
