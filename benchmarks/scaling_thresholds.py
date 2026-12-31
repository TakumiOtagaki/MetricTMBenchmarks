"""Enumerate both bounds once for the 1000-model samples; vary the threshold."""
import csv
import sys
from pathlib import Path

import numpy as np
from benchmarks.test_split import SEED, index, matching, rna_scale, sites


def main(cache,output):
    thresholds = np.arange(30,100)/100
    with output.open('w') as f:
        w = csv.writer(f)
        w.writerow(['target','N','tau','accept','reject','deferred'])
        for path in sorted(cache.glob('*.npz')):
            data = np.load(path)['coords']
            subset = np.sort(np.random.default_rng(SEED).permutation(len(data))[:1000])
            coords = data[subset]
            n,length,_ = coords.shape
            d = max(.5,1.24*np.cbrt(length-15)-1.8) if path.stem=='T1284' else rna_scale(length)
            p,feat = index(coords,SEED)
            accept = np.zeros(len(thresholds),dtype=int)
            reject = np.zeros_like(accept)
            for a in range(n-1):
                j = np.arange(a+1,n)
                i = np.full(len(j),a)
                lo = sites(p[i],p[j],d).mean(axis=1)
                hi = matching(feat,i,j,d,length)
                if np.any(lo>hi+1e-12):
                    raise ArithmeticError('Inverted numerical interval')
                accept += len(j)-np.searchsorted(np.sort(lo),thresholds)
                reject += np.searchsorted(np.sort(hi),thresholds)
            for tau,yes,no in zip(thresholds,accept,reject):
                w.writerow([path.stem,n,tau,yes,no,n*(n-1)//2-yes-no])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
