"""Find and record a rational feasible pose for each previously open long-RNA pair."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.certificate_audit import B, lower_bound, scale_interval, transform
from benchmarks.long_rna_closure import grid, roster
from benchmarks.test_split import fit, rna_scale, sites


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--prior',type=Path,default=Path('results/long-rna-pools'))
    args=p.parse_args()
    pending=roster(args.prior)
    with args.output.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target i j L lower_num lower_den qx qy qz qw tx ty tz cpu_s'.split())
        for target in sorted({t for t,_,_ in pending}):
            g=grid(args.cache,target)
            L=g.shape[1]
            d=rna_scale(L)
            pairs=[(i,j) for t,i,j in pending if t==target]
            for k in range(0,len(pairs),16):
                a,b=np.array(pairs[k:k+16]).T
                x,y=g[a]/10000.,g[b]/10000.
                best=np.full(len(a),-1.)
                chosen=x.copy()
                start=process_time()
                for offset in [-1,*np.linspace(0,L-L//4,7,dtype=int)]:
                    mask=np.ones((1,L,1))
                    if offset>=0:
                        mask[:]=0
                        mask[:,offset:offset+L//4]=1
                    z=fit(x,y,mask)
                    for step in range(31):
                        values=sites(z,y,d)
                        scores=values.mean(axis=1)
                        ix=scores>best
                        chosen[ix]=z[ix]
                        best=np.maximum(best,scores)
                        if step!=30:
                            z=fit(x,y,values[:,:,None]**2)
                fit_time=(process_time()-start)/len(a)
                for h,(i,j) in enumerate(zip(a,b)):
                    start=process_time()
                    rot,shift=transform(x[h],chosen[h])
                    n,q,t=lower_bound(g[i],g[j],rot,shift,scale_interval(L)[0])
                    w.writerow([target,i,j,L,n,B*L,*q,*t,f'{fit_time+process_time()-start:.6f}'])
                f.flush()


if __name__=='__main__':
    main()
