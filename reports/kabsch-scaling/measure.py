"""Run from this directory with repo root on PYTHONPATH. One CPU thread."""
import csv
import ctypes as ct
import sys
from pathlib import Path
from time import process_time_ns
import numpy as np
from benchmarks.test_split import fit, sites, rna_scale

targets = ['7PTK','7PTL','7PTQ','7PTS','7QDU']
lengths = [16,24,32,48,64,96,128,192,256,384,512]

def rk(x,y,d,steps):
    q = sites(fit(x,y,np.ones((*x.shape[:2],1))),y,d)
    for _ in range(steps):
        q = sites(fit(x,y,q[:,:,None]**2),y,d)
    return q.mean(axis=1)

def run(cache,lib,target):
    us = ct.CDLL(lib).fixed
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    us.argtypes = [arr,arr,ct.c_int,ct.c_double]
    us.restype = ct.c_double
    xyz = np.load(Path(cache)/(target+'.npz'))['xyz'].astype(float)
    rng = np.random.default_rng(1221+targets.index(target))
    i,j = rng.choice(len(xyz),20,replace=False).reshape(2,-1)
    with open(target+'.csv','w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target,L,i,j,repeat,method,batch_cpu_ms,score'.split(','))
        for n in rng.permutation(lengths+[xyz.shape[1]]):
            n = int(n)
            start = (xyz.shape[1]-n)//2
            x,y = [np.ascontiguousarray(xyz[k,start:start+n]) for k in (i,j)]
            d = rna_scale(n)
            jobs = {'US':lambda: [us(a,b,n,d) for a,b in zip(x,y)],
                    'RK1':lambda: [rk(a[None],b[None],d,10)[0] for a,b in zip(x,y)],
                    'RK10':lambda: rk(x,y,d,10),
                    'K':lambda: rk(x,y,d,0)}
            assert us(x[0],y[0],n,d)>0
            rk(x,y,d,10)
            for rep in range(3):
                for name in rng.permutation(list(jobs)):
                    t = process_time_ns()
                    scores = jobs[name]()
                    ms = (process_time_ns()-t)/1e6
                    assert all(0<s<=1.00000001 for s in scores)
                    for a,b,s in zip(i,j,scores):
                        w.writerow((target,n,a,b,rep,name,ms,s))
            f.flush()
            print(target,n,flush=True)

if __name__=='__main__':
    for target in sys.argv[3:]:
        run(sys.argv[1],sys.argv[2],target)
