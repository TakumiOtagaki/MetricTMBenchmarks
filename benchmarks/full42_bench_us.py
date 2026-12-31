"""Run fixed-correspondence US-align on one balanced shard of the 42 pools."""
import csv
import ctypes as ct
from pathlib import Path
import sys
from time import process_time_ns
import numpy as np
from benchmarks.test_split import rna_scale


def shard(cache, work, job, count):
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    us = ct.CDLL(str(work.resolve()/'fixed.so')).fixed
    us.argtypes = [arr, arr, ct.c_int, ct.c_double]
    us.restype = ct.c_double
    with open('results/review-1221/updates.csv') as f:
        targets = list(csv.DictReader(f))
    assert len(targets)==42 and 0<=job<count
    pairs = np.column_stack(np.triu_indices(152,1))[job::count]
    for row in sorted(targets,key=lambda r:-int(r['length'])):
        t,n = row['target'],int(row['length'])
        x = np.load(cache/(t+'.npy'))
        assert x.shape==(152,n,3)
        d = rna_scale(n)
        start = process_time_ns()
        scores = np.array([us(x[a],x[b],n,d) for a,b in pairs])
        sec = (process_time_ns()-start)*1e-9
        assert np.all((scores>0)&(scores<=1+1e-10))
        np.savez(work/f'{t}.{job}.npz',scores=scores,sec=sec,pairs=pairs)


if __name__=='__main__':
    shard(Path(sys.argv[1]),Path(sys.argv[2]),*map(int,sys.argv[3:]))
