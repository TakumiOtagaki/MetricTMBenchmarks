"""Attempt an integer rigid-motion cover on each remaining GCAA frame pair."""
import argparse
import csv
import ctypes
import gzip
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.md_exact_residual import DYADIC


def apply_cover(source, roster, library, outfile, nodes, depth, sample, prior, local):
    with np.load(source) as data:
        coords = data['coords'].astype(np.float64)
    with gzip.open(roster, 'rt') as f:
        pairs = [(int(r['frame1']), int(r['frame2'])) for r in csv.DictReader(f)]
    excluded = set()
    if prior:
        for path in prior:
            with path.open() as f:
                for row in csv.DictReader(f):
                    if Fraction(row['tau']) != Fraction(4, 5):
                        raise ValueError('Prior cutoff differs')
                    if int(row['rejected']):
                        excluded.add((int(row['frame1']), int(row['frame2'])))
    pairs = [pair for pair in pairs if pair not in excluded]
    if sample and len(pairs) > sample:
        idx = np.random.default_rng(20261206).choice(len(pairs), sample, replace=False)
        pairs = [pairs[i] for i in np.sort(idx)]
    used = np.unique(np.asarray(pairs, dtype=int)).tolist()
    coords = coords[used]
    ticks = np.rint(coords*DYADIC).astype(np.int64)
    np.testing.assert_array_equal(ticks.astype(float)/DYADIC, coords)
    scaled = ticks.astype(object)*10000
    nearest = (scaled+DYADIC//2)//DYADIC
    if np.any(2*np.abs(nearest*DYADIC-scaled) > DYADIC):
        raise ArithmeticError('Invalid input grid rounding')
    grids = np.ascontiguousarray(nearest, dtype=np.int64)
    index = {k:i for i,k in enumerate(used)}
    dll = ctypes.CDLL(str(library.resolve()))
    fn = dll.rigid_reject_at
    ptr = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    fn.argtypes = [ptr, ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                   ptr, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    fn.restype = ctypes.c_int
    with outfile.open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('frame1','frame2','tau','node_limit','translation_depth','local_quadratic',
                         'rejected','rotations','translations','empty_boxes','deepest','seconds'))
        for k, (a, b) in enumerate(pairs):
            stats = np.zeros(4, dtype=np.int64)
            start = perf_counter()
            state = fn(grids[index[a]],grids[index[b]],8,3000,nodes,depth,stats,4,5,int(local))
            if state not in (0,1):
                raise ValueError('Outside rigid cover input domain')
            writer.writerow((a,b,.8,nodes,depth,int(local),state,*stats,perf_counter()-start))
            if k%50 == 0:
                f.flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('roster', type=Path)
    ap.add_argument('library', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--nodes', type=int, default=2000)
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--sample', type=int)
    ap.add_argument('--prior', type=Path, nargs='*')
    ap.add_argument('--simple', action='store_false', dest='local')
    args = ap.parse_args()
    apply_cover(args.source, args.roster, args.library, args.output, args.nodes, args.depth,
                args.sample, args.prior, args.local)
