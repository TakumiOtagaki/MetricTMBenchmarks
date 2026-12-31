"""Attempt finer, fully checked poses only for candidates remaining below the audit threshold."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.fractional_pilot import DEST
from benchmarks.fractional_positive_audit import FINE,d_lower,fine_witness,fit_rt
from benchmarks.test_split import SEED,rna_scale,sites


def run(source,grids,dest):
    tag=source.stem
    with (dest/(tag+'_positive_open.csv')).open() as f:
        missing=[(int(r['i']),int(r['j'])) for r in csv.DictReader(f)]
    with np.load(source) as z:
        raw=z['coords']
    x=raw[np.sort(np.random.default_rng(SEED).permutation(len(raw))[:1000])]
    with np.load(grids/(tag+'.npz')) as z:
        fine=z['fine']
    L=x.shape[1]
    protein=tag=='T1284'
    d=max(.5,1.24*np.cbrt(L-15)-1.8) if protein else rna_scale(L)
    dlo=d_lower(L,protein,FINE)
    with (dest/(tag+'_positive_boundary.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow('i j source numerator denominator cells_per_A qx qy qz qw tx ty tz updates'.split())
        for i,j in missing:
            a,b=x[i:i+1],x[j:j+1]
            w=np.ones((1,L,1))
            for step in range(65):
                r,t,z=fit_rt(a,b,w)
                v=sites(z,b,d)
                if v.mean()>=.8:
                    n,den,q,tr=fine_witness(fine[i],fine[j],r[0],t[0],dlo)
                    if 5*n>=4*den:
                        wr.writerow([i,j,'boundary_pair',n,den,FINE,*q,*tr,step])
                        break
                w=v[:,:,None]**2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('grids',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    a=p.parse_args()
    run(a.source,a.grids,a.output)
