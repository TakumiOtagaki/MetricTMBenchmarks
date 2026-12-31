"""Replay the curvature certificate for every prefix-compatible R2454 witness."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.curvature_benchmark import load_kernel
from benchmarks.curvature_catalogue import call


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--base',type=Path,default=Path('results/extended_study'))
    p.add_argument('--grid',type=Path,default=Path('/tmp/metrictm-md/R2454_300k.npz'))
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-curvature.so'))
    p.add_argument('--cap',type=int,default=100000)
    p.add_argument('--independent-hard8',action='store_true')
    a=p.parse_args()
    with np.load(a.grid) as z:
        g,names=z['grid'],z['model_id']
        assert str(z['source_sha256'])=='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685'
    fn=None if a.independent_hard8 else load_kernel(a.lib)
    picked={}
    for tag in ('anchor','follow65'):
        with gzip.open(a.base/f'weight_R2454_{tag}_replay.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                key=int(r['i']),int(r['j'])
                if key in picked:raise ValueError('duplicate roster pair')
                picked[key]=r
    if a.independent_hard8:
        from benchmarks.weight_curvature import solve
        path=Path('reports/followup/md/R2454/rigid200000.csv')
        with path.open() as f:
            hard=[r for r in csv.DictReader(f) if int(r['rejected'])==0]
        if len(hard)!=8:raise ValueError('unexpected hard subset')
        with a.out.open('x') as f:
            w=csv.writer(f)
            w.writerow('archive_i archive_j cap rejected visited leaves pending seconds'.split())
            for rr in hard:
                i,j=int(rr['i']),int(rr['j'])
                r=picked[i,j]
                if names[i]!=int(rr['archive_i']) or names[j]!=int(rr['archive_j']):
                    raise ValueError('source archive identity mismatch')
                start=perf_counter()
                done,n,l,u,_=solve(g[i],g[j],180000,1,list(map(int,r['lo'].split())),
                                   list(map(int,r['hi'].split())),int(r['bins']),a.cap,
                                   adaptive=True,geometry=True)
                w.writerow((names[i],names[j],a.cap,done,n,l,u,perf_counter()-start))
                f.flush()
        return
    with gzip.open(a.base/'trimmed_R2454_prefix_verified.csv.gz','rt') as f:
        keys=[(int(r['i']),int(r['j'])) for r in csv.DictReader(f) if r['status']=='feasible']
    if len(keys)!=78:raise ValueError('unexpected prefix witnesses')
    with a.out.open('x') as f:
        w=csv.writer(f);w.writerow('i j archive_i archive_j stage answer nodes seconds'.split())
        for i,j in keys:
            r=picked[i,j]
            if names[i]!=int(r['archive_i']) or names[j]!=int(r['archive_j']):raise ValueError('identity mismatch')
            if int(r['anchor_pruned']):stage,ans,n,dt='anchor','R',0,0
            elif int(r['cover_pruned']):stage,ans,n,dt='chord','R',int(r['visited']),float(r['cover_s'])
            else:
                lo=np.asarray(r['lo'].split(),np.int64)
                hi=np.asarray(r['hi'].split(),np.int64)
                ans,n,dt,_=call(fn,g[i],g[j],180000,180000,a.cap,lo,hi,int(r['bins']))
                stage='curvature'
            w.writerow([i,j,names[i],names[j],stage,ans,n,dt]);f.flush()


if __name__=='__main__':main()
