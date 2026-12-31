"""Source-enclosed curvature calls on the 42-pool residual or held-out R2454 pairs."""
import argparse
import csv
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.curvature_benchmark import load_kernel
from benchmarks.fractional_quantized import scale_upper
from benchmarks.weight_pose_probe import direct_scores

BASE=Path('results/extended_study')


def call(fn,x,y,dhi,dlo,cap,lo=None,hi=None,bins=1,rounding=1,witness=None,cutoff=None,adaptive=1):
    """Return R/A/U at the actual d in [dlo,dhi]; rationally replay any pose at dlo."""
    n=len(x)
    w=np.zeros(n,np.int64)
    p=np.zeros(4,np.int64)
    counts=np.zeros(8,np.int64)
    if lo is None:lo=np.zeros(n,np.int64)
    if hi is None:hi=np.full(n,bins,np.int64)
    start=perf_counter()
    tau=Fraction(4,5) if cutoff is None else Fraction(cutoff)
    extra=[] if cutoff is None else [tau.numerator,tau.denominator]
    v=fn(x,y,n,dhi,rounding,cap,lo,hi,bins,adaptive,1,counts,w,p,*extra)
    if v<0:raise ValueError('native cover input outside range')
    label={0:'U',1:'R',2:'A'}[v]
    if v==2:
        terms=direct_scores(x.astype(object),y.astype(object),dlo,w,p)
        # The frozen translation is defined using the *grid* centroids. On
        # source coordinates the two endpoint errors sum to at most sqrt(3) ticks.
        if rounding:
            den=int(sum(map(int,w)))*sum(int(a)**2 for a in p)
            terms=[(a,a+(isqrt(b-a)+1+isqrt(3*den**2)+1)**2) for a,b in terms]
        actual=sum(Fraction(a,b) for a,b in terms)/n
        if actual<tau:label='U'
        elif witness is not None:
            witness.update(weights=' '.join(map(str,w)),quaternion=' '.join(map(str,p)),
                           lower=str(Fraction(10**12*actual.numerator//actual.denominator,10**12)))
    return label,int(counts[0]),perf_counter()-start,int(counts[6])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['test42','r2454'])
    cli.add_argument('output',type=Path)
    cli.add_argument('--cap',type=int,default=64)
    cli.add_argument('--seed',type=int,default=20261208)
    cli.add_argument('--sample',type=int,default=32,help='Number of held-out models')
    cli.add_argument('--open-only',type=Path,help='restrict to unresolved rows of earlier output')
    cli.add_argument('--data',type=Path,default=Path('/tmp/mt-write/exact42-decimal'))
    cli.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-curvature-192.so'))
    a=cli.parse_args()
    fn=load_kernel(a.lib)
    retained=None
    if a.open_only:
        with a.open_only.open() as f:
            retained={(r['target'],int(r['i']),int(r['j'])) for r in csv.DictReader(f) if r['answer']=='U'}
    with a.output.open('x') as fp:
        out=csv.writer(fp)
        out.writerow('target i j source_i source_j sites cap reference ref_stage answer nodes seconds attained_lower_at_grid_dhi'.split())
        def evaluate(t,i,j,si,sj,grid,dhi,dlo,gold,stage):
            if retained is not None and (t,i,j) not in retained:return
            ans,nodes,sec,lower=call(fn,grid[i],grid[j],dhi,dlo,a.cap)
            if ans!='U' and gold not in ['U',ans]:raise ArithmeticError((t,i,j,gold,ans))
            out.writerow((t,i,j,si,sj,len(grid[i]),a.cap,gold,stage,ans,nodes,sec,lower/(len(grid[i])*10**9)))
            fp.flush()
        if a.mode=='test42':
            with (BASE/'complete_run/pairs.csv').open() as f:
                rows=[r for r in csv.DictReader(f) if r['proof_stage'].startswith('cover_')]
            if len(rows)!=1037:raise ValueError('different retained reference set')
            with (a.data/'manifest.csv').open() as f:
                for m in csv.DictReader(f):
                    t=m['target'];n=int(m['sites'])
                    d=scale_upper(n,m['molecule']=='protein',100000)
                    with np.load(a.data/m['file']) as ar:grid=ar['medium']
                    for r in rows:
                        if r['target']!=t:continue
                        i,j=int(r['i']),int(r['j'])
                        evaluate(t,i,j,i,j,grid,d,d-1,r['label'],r['proof_stage'])
        else:
            with np.load('/tmp/metrictm-md/R2454_full_grids.npz') as ar:
                grid,ids=ar['rigid'],ar['model_id']
                assert str(ar['source_sha256'])=='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685'
            with (BASE/'fractional/R2454_roster.csv').open() as f:
                past={int(r['archive_identifier']) for r in csv.DictReader(f)}
            with np.load('reports/followup/md/R2454/full_graph/after_rotation_fast.npz') as ar:
                np.testing.assert_array_equal(ids,ar['id'])
                ref=ar['state']
            n=len(ids)
            sample=np.sort(np.random.default_rng(a.seed).choice(
                [i for i,key in enumerate(ids) if key not in past],a.sample,replace=False))
            for z,i in enumerate(sample):
                for j in sample[z+1:]:
                    pos=i*(2*n-1-i)//2+j-i-1
                    gold={-1:'R',0:'U',1:'A'}[ref[pos]]
                    evaluate('R2454',i,j,ids[i],ids[j],grid,180000,180000,gold,'after_rotation_fast')


if __name__=='__main__':main()
