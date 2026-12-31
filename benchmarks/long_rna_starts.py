"""Test four half-chain starts on every long-RNA pair left open by integer replay."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import lower_bound, scale_interval, transform
from benchmarks.long_rna_pools import load_pool, single
from benchmarks.test_split import fit, rna_scale, sites


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data','extracted','out'):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    with gzip.open(args.out/'certificates.csv.gz','rt') as f:
        decided = {(r['target'],int(r['i']),int(r['j'])) for r in csv.DictReader(f)}
    with (args.out/'additional-starts.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target i j single10 single200 lower_num lower_den qx qy qz qw tx ty tz'.split())
        for target in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
            xyz,_ = load_pool(args.data,args.extracted,target)
            n,L,_ = xyz.shape
            d = rna_scale(L)
            pairs = [(i,j) for i in range(n) for j in range(i+1,n) if (target,i,j) not in decided]
            for k in range(0,len(pairs),64):
                a,b = np.array(pairs[k:k+64]).T
                x,y = xyz[a],xyz[b]
                best = np.zeros(len(a))
                chosen = x.copy()
                for start in np.linspace(0,L-L//2,4,dtype=int):
                    weights = np.zeros((1,L,1))
                    weights[:,start:start+L//2] = 1
                    z = fit(x,y,weights)
                    for step in range(11):
                        vals = sites(z,y,d)
                        score = vals.mean(axis=1)
                        take = score > best
                        chosen[take] = z[take]
                        best = np.maximum(best,score)
                        if step < 10:
                            z = fit(x,y,vals[:,:,None]**2)
                for t in np.flatnonzero(best>=.8):
                    rot,shift = transform(x[t],chosen[t])
                    num,q,tr = lower_bound(np.rint(x[t]*10000).astype(int),np.rint(y[t]*10000).astype(int),
                                           rot,shift,scale_interval(L)[0])
                    den = L*1000000
                    if 5*num < 4*den:
                        continue
                    xx,yy = x[t:t+1],y[t:t+1]
                    baseline = single(xx,yy,d)[0]
                    z = fit(xx,yy,np.ones((1,L,1)))
                    for _ in range(200):
                        z = fit(xx,yy,sites(z,yy,d)[:,:,None]**2)
                    w.writerow([target,a[t],b[t],baseline,sites(z,yy,d).mean(),num,den,*q,*tr])
                    f.flush()


if __name__ == '__main__':
    main()
