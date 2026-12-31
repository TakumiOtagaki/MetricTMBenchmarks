"""Replay a bounded integer pose cover on the 376 remaining long-RNA pairs."""
import argparse
import csv
import ctypes
import gzip
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from benchmarks.certificate_audit import scale_interval


def roster(base):
    with (base / 'replay.csv').open() as f:
        models = {r['target']: int(r['distinct']) for r in csv.DictReader(f)}
    verdicts = {}
    for filename in ('certificates', 'assignment-bounds', 'assignment-full-bounds'):
        with gzip.open(base / (filename + '.csv.gz'), 'rt') as f:
            for r in csv.DictReader(f):
                key = r['target'], int(r['i']), int(r['j'])
                assert key[0] in models and 0 <= key[1] < key[2] < models[key[0]]
                assert key not in verdicts
                if filename == 'certificates':
                    k, n, d = r['kind'], int(r['numerator']), int(r['denominator'])
                else:
                    k, n, d = 'upper', int(r['upper_num']), int(r['upper_den'])
                assert d > 0 and ((k == 'upper' and 5*n < 4*d) or (k == 'lower' and 5*n >= 4*d))
                verdicts[key] = k
    return [(t,i,j) for t,n in models.items() for i,j in combinations(range(n),2)
            if (t,i,j) not in verdicts]


@lru_cache(None)
def grid(cache,target):
    with np.load(cache / (target + '.npz')) as f:
        return np.ascontiguousarray(f['grid'], dtype=np.int64)


@lru_cache(None)
def solver(library):
    fn=ctypes.CDLL(str(library.resolve())).rigid_reject_at
    ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    integer=ctypes.c_int64
    fn.argtypes=[ptr,ptr,integer,integer,integer,ctypes.c_int,ptr,integer,integer,ctypes.c_int]
    fn.restype=ctypes.c_int
    return fn


def run(task):
    key, args = task
    target,i,j = key
    g = grid(args.cache, target)
    L = g.shape[1]
    stats = np.zeros(4,dtype=np.int64)
    d = scale_interval(L)[1]
    start = process_time()
    status = solver(args.library)(g[i],g[j],L,d,args.nodes,args.depth,stats,4,5,args.mode)
    cpu = process_time()-start
    if status not in (0,1):
        raise RuntimeError((key,status))
    digest = hashlib.sha256(g[[i,j]].astype('<i8',copy=False).tobytes()).hexdigest()
    return [*key,L,d,digest,'reject' if status else 'open',*stats,f'{cpu:.6f}']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--prior',type=Path,default=Path('results/long-rna-pools'))
    p.add_argument('--previous',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--extracted',type=Path)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--nodes',type=int,default=30000)
    p.add_argument('--depth',type=int,default=12)
    p.add_argument('--mode',type=int,default=0)
    args=p.parse_args()
    pairs=roster(args.prior)
    if args.previous:
        with args.previous.open() as f:
            rows=list(csv.DictReader(f))
        previous={(r['target'],int(r['i']),int(r['j'])) for r in rows if r['verdict']=='open'}
        if not previous.issubset(set(pairs)):
            raise ValueError('previous roster is inconsistent')
        pairs=[k for k in pairs if k in previous]
    if (args.data is None)!=(args.extracted is None):
        p.error('--data and --extracted must be supplied together')
    if args.data and args.extracted:
        from benchmarks.long_rna_replay import source_grid
        args.cache.mkdir(exist_ok=True,parents=True)
        with (args.prior/'models.csv').open() as f:
            models=list(csv.DictReader(f))
        with (args.out.parent/'source-grids.csv').open('w',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['target','source_files','traces','length','grid_sha256'])
            for target in sorted({k[0] for k in pairs}):
                members=[r for r in models if r['target']==target]
                for r in members:
                    digest=hashlib.sha256((args.extracted/r['member']).read_bytes()).hexdigest()
                    if digest!=r['file_sha256']:
                        raise ValueError(f"source hash mismatch for {r['member']}")
                g,_=source_grid(args.data,args.extracted,target,models)
                np.savez(args.cache/(target+'.npz'),grid=g)
                digest=hashlib.sha256(g.astype('<i8',copy=False).tobytes()).hexdigest()
                writer.writerow([target,len(members),len(g),g.shape[1],digest])
    start=perf_counter()
    with ProcessPoolExecutor(args.jobs) as pool, args.out.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target i j L d_upper grid_sha256 verdict rotation_cells translation_boxes empty_boxes max_depth cpu_s'.split())
        for row in pool.map(run,((k,args) for k in pairs),chunksize=1):
            w.writerow(row)
            f.flush()
    print(f'{len(pairs)} pairs, {perf_counter()-start:.3f} wall seconds',flush=True)


if __name__=='__main__':
    main()
