"""Does reweighting help if we start from US-align's own rotation and translation?"""
import csv
import ctypes as ct
import gzip
from pathlib import Path
import sys
import numpy as np
from measure import sites, fit, rna_scale

def run(cache,lib):
    motion = ct.CDLL(lib).motion
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    motion.argtypes = [arr,arr,ct.c_int,ct.c_double,arr]
    motion.restype = ct.c_double
    with gzip.open('polish.csv.gz','wt') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target i j US US1 US10'.split())
        for p in sorted(Path(cache).glob('*.npy')):
            xyz = np.load(p)
            i,j = np.triu_indices(len(xyz),1)
            x,y = xyz[i],xyz[j]
            n = x.shape[1]
            d = rna_scale(n)
            z = np.empty_like(x)
            base = [motion(a,b,n,d,c) for a,b,c in zip(x,y,z)]
            q = sites(z,y,d)
            np.testing.assert_allclose(q.mean(axis=1),base,atol=1e-11,rtol=0)
            for k in range(10):
                q = sites(fit(x,y,q[:,:,None]**2),y,d)
                if k==0:
                    one = q.mean(axis=1)
            for a,b,s,t,u in zip(i,j,base,one,q.mean(axis=1)):
                assert s<=t+1e-10 and t<=u+1e-10
                w.writerow([p.stem,a,b,s,t,u])

if __name__=='__main__':
    run(*sys.argv[1:])
