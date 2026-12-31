"""Held-out GCAA queries with the specialized eight-residue integer scan."""
import argparse
import csv
import ctypes
import hashlib
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_matching import EdgeSet, full_edges
from benchmarks.md_exact_residual import COARSE, distance_grids, shortfall_floor
from benchmarks.md_fixed_queries import encode
from benchmarks.online_index import upper
from benchmarks.test_split import SEED, sites


def kernel(libpath, maximum):
    table = np.array([shortfall_floor(g,1000,COARSE) for g in range(maximum+1)],dtype=np.uint32)
    if int(table.max())*4>=2**32 or (table[1:]<table[:-1]).any():
        raise ArithmeticError('Invalid integer upper bound')
    ptr = np.ctypeslib.ndpointer(dtype=np.uint32,flags='C_CONTIGUOUS')
    fn = ctypes.CDLL(str(libpath.resolve())).gcaa_open_row
    fn.argtypes = [ptr,ptr,ctypes.c_size_t,ctypes.c_uint32,ptr]
    fn.restype = ctypes.c_size_t
    return fn,table


def run(source, libpath, reference, output):
    with np.load(source) as archive:
        raw = archive['coords'].astype(np.float64)
    if raw.shape != (28560, 8, 3):
        raise ValueError('Expected the complete eight-residue GCAA archive')
    order = np.random.default_rng(SEED).permutation(len(raw))
    rng = np.random.default_rng(SEED)
    matchings = np.stack([rng.permutation(8).reshape(4, 2) for _ in range(8)])
    graph = EdgeSet(8, full_edges(8))
    edge_ids = graph.lookup[matchings[:, :, 0], matchings[:, :, 1]]
    with reference.open() as f:
        refs = {(r['split'], r['tau']): r['sha256'] for r in csv.DictReader(f)
                if r['system'] == 'gcaa' and r['mode']=='scan'}
    rows = []
    for split in ['random', 'last-block']:
        if split == 'random':
            q, db = raw[order[:512]], raw[order[512:]]
        else:
            q, db = raw[-512:], raw[np.random.default_rng(SEED).permutation(len(raw)-512)]
        start = perf_counter()
        poses, full = encode(db, db[0], matchings)
        db_float = perf_counter()-start
        start = perf_counter()
        qposes, qfull = encode(q, db[0], matchings)
        q_float = perf_counter()-start
        start = perf_counter()
        _, lengths = distance_grids(db, graph.edges)
        features = np.empty((len(db)+1, 8, 4), dtype=np.uint32)
        features[:-1] = lengths[:,edge_ids]
        db_int = perf_counter()-start
        start = perf_counter()
        _, qlength = distance_grids(q, graph.edges)
        qfeatures = np.ascontiguousarray(qlength[:,edge_ids], dtype=np.uint32)
        q_int = perf_counter()-start
        start = perf_counter()
        # All queries and database frames are already materialized for this static batch.
        maximum = max(int(lengths.max()), int(qlength.max()))
        fn,table=kernel(libpath,maximum)
        ids = np.empty(len(db),dtype=np.uint32)
        setup = perf_counter()-start
        for tau_str in ['0.8','0.95']:
            if (split,tau_str) not in refs:
                continue
            tau = float(tau_str)
            allowed = int(8*COARSE*(1-Fraction(tau_str)))
            for rep in range(3):
                digest = hashlib.sha256()
                latencies = []
                screened = accepted = unresolved = 0
                for xyz, values, integer in zip(qposes, qfull, qfeatures):
                    start = perf_counter()
                    features[-1] = integer
                    count = fn(features, table, len(db), allowed, ids)
                    candidates = ids[:count]
                    score = sites(poses[candidates],xyz,.3).mean(axis=1)
                    found = candidates[score>=tau]
                    other = candidates[score<tau]
                    deferred = other[upper(abs(full[other]-values),.3,8)>=tau]
                    latencies.append(perf_counter()-start)
                    for block in (found, deferred):
                        digest.update(np.asarray([len(block)], dtype='<i8').tobytes())
                        digest.update(block.astype('<i8').tobytes())
                    screened += count
                    accepted += len(found)
                    unresolved += len(deferred)
                if digest.hexdigest()!=refs[(split,tau_str)]:
                    raise AssertionError('Accepted or deferred pair IDs differ from NumPy baseline')
                prep = db_float+q_float+db_int+q_int+setup
                rows.append(dict(split=split,tau=tau_str,rep=rep,database=len(db),queries=len(q),
                                 db_float_s=db_float,q_float_s=q_float,db_integer_s=db_int,
                                 q_integer_s=q_int,setup_s=setup,warm_s=sum(latencies),
                                 total_s=sum(latencies)+prep,p50_ms=1e3*np.median(latencies),
                                 p95_ms=1e3*np.percentile(latencies,95),screened=screened,
                                 accepted=accepted,unresolved=unresolved,sha256=digest.hexdigest()))
    with output.open('w') as out:
        writer = csv.DictWriter(out, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','library','reference','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.source,args.library,args.reference,args.output)
