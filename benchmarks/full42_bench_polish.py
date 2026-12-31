"""Restart from the exact transform returned by the measured US-align version."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
from benchmarks.test_split import fit, sites, rna_scale
from benchmarks.full42_bench_rk import PAIR


def polish(cache,work,job,count):
    arr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    us = ct.CDLL(str(work.resolve()/'motion.so')).motion
    us.argtypes = [arr,arr,ct.c_int,ct.c_double,arr]
    us.restype = ct.c_double
    pairs = PAIR[job::count]
    for path in sorted(cache.glob('*.npy')):
        xyz = np.load(path)
        n = xyz.shape[1]
        d = rna_scale(n)
        x,y = xyz[pairs[:,0]],xyz[pairs[:,1]]
        z = np.empty_like(x)
        base = np.array([us(a,b,n,d,c) for a,b,c in zip(x,y,z)])
        with np.load(work/f'{path.stem}.{job}.npz') as p:
            np.testing.assert_array_equal(p['pairs'],pairs)
            np.testing.assert_array_equal(p['scores'],base)
        q = sites(z,y,d)
        np.testing.assert_allclose(q.mean(axis=1),base,atol=1e-11,rtol=0)
        scores = [base]
        for k in range(10):
            q = sites(fit(x,y,q[:,:,None]**2),y,d)
            scores.append(q.mean(axis=1))
        assert (np.diff(scores,axis=0)>=-1e-10).all()
        np.save(work/f'{path.stem}.{job}.polish.npy',np.stack(scores,axis=1))


if __name__=='__main__':
    polish(Path(sys.argv[1]),Path(sys.argv[2]),*map(int,sys.argv[3:]))


def collect(work,dest,count):
    import csv
    import gzip
    with open(dest/'summary.csv') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==42
    with open(dest/'polish.csv','w') as f, gzip.open(dest/'polish-pairs.csv.gz','wt') as g:
        w = csv.writer(f,lineterminator='\n')
        v = csv.writer(g,lineterminator='\n')
        w.writerow(['target',*['us'+str(i) for i in range(11)]])
        v.writerow('target i j first_hit'.split())
        total = np.zeros(11,dtype=int)
        examples = []
        for row in rows:
            t = row['target']
            scores = np.zeros((len(PAIR),11))
            for job in range(count):
                scores[job::count] = np.load(work/f'{t}.{job}.polish.npy')
            hits = scores>=.8
            assert not (hits[:,:-1] & ~hits[:,1:]).any()
            first = np.where(hits.any(axis=1),hits.argmax(axis=1),-1)
            with np.load(work/f'{t}.rk.npz') as rk:
                np.testing.assert_array_equal(first>=0,rk['screen']>0)
                for i,j in {'2IXZ':[(125,132)],'2L3E':[(130,132)]}.get(t,[]):
                    k = np.flatnonzero((PAIR==[i,j]).all(axis=1)).item()
                    examples.extend([[t,i,j,'Kabsch',*rk['scores'][k]],
                                     [t,i,j,'US-align',*scores[k]]])
            sums = hits.sum(axis=0)
            assert sums[0]==int(row['us_hits'])
            total += sums
            w.writerow([t,*sums])
            v.writerows((t,i,j,k) for (i,j),k in zip(PAIR,first) if k>=0)
    with open(dest/'examples.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['target','i','j','start',*['k'+str(i) for i in range(11)]])
        w.writerows(examples)
    print(total)
