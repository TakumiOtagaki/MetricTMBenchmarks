"""Cover a full ensemble by direct feasible edges from a seed-ordered representative."""
import csv
import gzip
import sys
from pathlib import Path

import numpy as np
from benchmarks.test_split import SEED, fit, rna_scale, sites


def main(cache,out):
    with gzip.open(out/'cover.csv.gz','wt') as f, (out/'cover_summary.csv').open('w') as g:
        writer,summary = csv.writer(f),csv.writer(g)
        writer.writerow(['target','model','representative','common_frame_score'])
        summary.writerow(['target','models','representatives','largest_group','lowest_assigned_score'])
        for path in sorted(cache.glob('*.npz')):
            with np.load(path) as z:
                coords,names = z['coords'],z['names']
            n,length,_ = coords.shape
            d = max(.5,1.24*np.cbrt(length-15)-1.8) if path.stem=='T1284' else rna_scale(length)
            pivot = np.random.default_rng(SEED).integers(n)
            poses = fit(coords,coords[pivot:pivot+1],np.ones((1,length,1)))
            remaining = np.random.default_rng(SEED+1).permutation(n)
            assigned = np.full(n,-1)
            values = np.zeros(n)
            while len(remaining):
                rep = remaining[0]
                scores = sites(poses[remaining],poses[rep:rep+1],d).mean(axis=1)
                keep = scores>=.8
                chosen = remaining[keep]
                assigned[chosen],values[chosen] = rep,scores[keep]
                remaining = remaining[~keep]
            if np.any(assigned<0) or np.any(values<.8):
                raise ValueError('Invalid representative assignment')
            verify = sites(poses,poses[assigned],d).mean(axis=1)
            np.testing.assert_allclose(values,verify,rtol=0,atol=1e-14)
            for i,rep in enumerate(assigned):
                writer.writerow([path.stem,names[i],names[rep],values[i]])
            counts = np.bincount(assigned)
            summary.writerow([path.stem,n,np.count_nonzero(counts),counts.max(),values.min()])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
