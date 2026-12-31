"""Compare all 435 pairs per target, using identical full precision input."""
import csv
import ctypes as ct
import gzip
from time import process_time_ns
from pathlib import Path
import sys
import numpy as np
from measure import rk, fit, sites, rna_scale

def multi(x,y,d):
    best = rk(x,y,d,10)
    n = x.shape[1]
    for start in np.linspace(0,n-n//2,4,dtype=int):
        w = np.zeros((1,n,1))
        w[:,start:start+n//2] = 1
        q = sites(fit(x,y,w),y,d)
        for _ in range(10):
            q = sites(fit(x,y,q[:,:,None]**2),y,d)
        best = np.maximum(best,q.mean(axis=1))
    return best

def run(cache,lib):
    us = ct.CDLL(lib).fixed
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    us.argtypes = [arr,arr,ct.c_int,ct.c_double]
    us.restype = ct.c_double
    paths = sorted(Path(cache).glob('*.npy'))
    assert len(paths)==42
    rng = np.random.default_rng(1221)
    with open('cpu.csv','w') as f, gzip.open('scores.csv.gz','wt') as g:
        w = csv.writer(f,lineterminator='\n')
        v = csv.writer(g,lineterminator='\n')
        w.writerow('target L repeat method cpu_ms'.split())
        for path in paths:
            xyz = np.load(path)
            n = xyz.shape[1]
            i,j = np.triu_indices(len(xyz),1)
            x,y = xyz[i],xyz[j]
            d = rna_scale(n)
            jobs = {'US':lambda:np.array([us(a,b,n,d) for a,b in zip(x,y)]),
                    'five':lambda:multi(x,y,d)}
            for k in [0,1,2,5,10]:
                jobs[str(k)] = lambda k=k:rk(x,y,d,k)
            if path==paths[0]:
                v.writerow(['target','L','i','j',*jobs])
                for job in jobs.values():
                    job()
            out = {}
            for rep in range(3):
                for name in rng.permutation(list(jobs)):
                    t = process_time_ns()
                    scores = jobs[name]()
                    ms = (process_time_ns()-t)/1e6
                    assert np.all((scores>0)&(scores<=1.000000001))
                    if rep:
                        np.testing.assert_array_equal(scores,out[name])
                    out[name] = scores
                    w.writerow([path.stem,n,rep,name,ms])
            for a,b,*scores in zip(i,j,*(out[name] for name in jobs)):
                v.writerow([path.stem,n,a,b,*scores])
            f.flush()

if __name__=='__main__':
    run(*sys.argv[1:])
