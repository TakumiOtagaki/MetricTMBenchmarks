"""Integer exhaustive GCAA matching screen and exact replay of fractional assignments."""
import argparse
import csv
import ctypes
import hashlib
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.fractional_matching import EdgeSet, full_edges, penalties_for
from benchmarks.test_split import SEED

DYADIC = 1 << 40
FINE = 10**15
COARSE = 10**6


def shortfall_floor(gap, length_unit, score_unit):
    """Floor a lower bound on w((gap/length_unit)/(3/10)) using integers."""
    a, b = 10*int(gap), 3*length_unit
    if 3*a*a <= 4*b*b:
        return score_unit*2*a*a//(4*b*b+a*a)
    radicand = a*a+4*b*b
    root = isqrt(radicand)
    ceil_root = root+int(root*root < radicand)
    return score_unit*(3*a-ceil_root)//(2*a)


def distance_grids(coords, edges):
    scaled = coords*DYADIC
    if (np.abs(scaled) >= 2**62).any():
        raise ValueError('Input exceeds the verified integer coordinate range')
    xyz = np.rint(scaled).astype(np.int64)
    np.testing.assert_array_equal(xyz.astype(float)/DYADIC, coords)
    # For squared raw grid distance p, floor(scale*sqrt(p)/DYADIC)
    # equals isqrt(p*scale**2)//DYADIC. No floating distance enters either grid.
    fine = np.empty((len(coords), len(edges)), dtype=np.int64)
    milli = np.empty_like(fine)
    for k, (i, j) in enumerate(edges):
        delta = xyz[:, i].astype(object)-xyz[:, j].astype(object)
        p = (delta*delta).sum(axis=1)
        fine[:, k] = [isqrt(v) for v in p]
        milli[:, k] = [isqrt(v*10**6)//DYADIC for v in p]
    return fine, milli


def open_roster(milli, graph, library, audit_small=True):
    n = len(milli)
    rng = np.random.default_rng(SEED)
    matchings = np.stack([rng.permutation(8).reshape(4, 2) for _ in range(8)])
    np.testing.assert_array_equal(np.sort(matchings.reshape(8, 8), axis=1),
                                  np.broadcast_to(np.arange(8), (8, 8)))
    edges = graph.lookup[matchings[:, :, 0], matchings[:, :, 1]]
    if milli.min() < 0 or milli.max() >= 2**32 or n >= 2**32:
        raise ValueError('Input does not fit the uint32 kernel')
    features = np.ascontiguousarray(milli[:, edges], dtype=np.uint32)
    table = np.array([shortfall_floor(g, 1000, COARSE) for g in range(int(features.max())+1)],
                     dtype=np.uint32)
    if not np.all(table[1:] >= table[:-1]) or int(table.max())*4 >= 2**32:
        raise ValueError('Invalid penalty lookup table')
    dll = ctypes.CDLL(str(library.resolve()))
    fn = dll.gcaa_open_row
    ptr = np.ctypeslib.ndpointer(dtype=np.uint32, flags='C_CONTIGUOUS')
    fn.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_uint32, ptr]
    fn.restype = ctypes.c_size_t
    buffer = np.empty(n, dtype=np.uint32)
    required = 8*COARSE//5
    first, second = [], []
    for j in range(n):
        count = fn(features, table, j, required, buffer)
        ids = buffer[:count]
        if audit_small and n <= 1000:
            # Independent vectorized integer oracle for small reproduction runs.
            gap = np.maximum(np.abs(features[:j].astype(np.int64)-features[j])-1, 0)
            expected = np.flatnonzero((table[gap].sum(axis=2) <= required).all(axis=1))
            np.testing.assert_array_equal(ids, expected)
        first.append(ids.copy())
        second.append(np.full(count, j, dtype=np.uint32))
    return np.concatenate(first), np.concatenate(second)


def fractional_roster(coords, graph, fine, a, b):
    features = graph.features(coords)
    unresolved = np.empty(len(a), dtype=bool)
    upper_num = np.empty(len(a), dtype=np.int64)
    upper_den = 16*FINE
    cert_sha = hashlib.sha256()
    for start in range(0, len(a), 512):
        chunk = slice(start, start+512)
        weights = penalties_for(features[a[chunk]], features[b[chunk]], .3)
        for k, w in enumerate(weights, start=start):
            cert = graph.fractional(w)
            selected = graph.edges[cert.ids]
            degree = np.zeros(8, dtype=int)
            np.add.at(degree, selected[:, 0], cert.twice)
            np.add.at(degree, selected[:, 1], cert.twice)
            if np.any(degree > 2) or not np.isin(cert.twice, (1, 2)).all():
                raise ArithmeticError('Non-feasible matching certificate')
            gaps = np.maximum(0, np.abs(fine[a[k], cert.ids]-fine[b[k], cert.ids])-1)
            total = sum(int(c)*shortfall_floor(g, DYADIC, FINE) for c, g in zip(cert.twice, gaps))
            upper_num[k] = upper_den-total
            unresolved[k] = 5*int(upper_num[k]) >= 4*upper_den
            cert_sha.update(bytes([len(cert.ids)]))
            cert_sha.update(np.column_stack((cert.ids, cert.twice)).astype('u1').tobytes())
    return unresolved, upper_num, upper_den, cert_sha.hexdigest()


def digest(a, b):
    pairs = np.column_stack((a, b)).astype('<u4', copy=False)
    return hashlib.sha256(pairs.tobytes()).hexdigest()


def run(source, library, roster, summary, limit=None):
    with np.load(source) as z:
        coords = z['coords'][:limit].astype(np.float64)
        if str(z['molecule']) != 'rna' or coords.shape[1:] != (8, 3):
            raise ValueError('Expected the 8-residue GCAA archive')
    if len(coords) < 2:
        raise ValueError('Need at least two frames')
    graph = EdgeSet(8, full_edges(8))
    tick = perf_counter()
    fine, milli = distance_grids(coords, graph.edges)
    grid_time = perf_counter()-tick
    tick = perf_counter()
    a, b = open_roster(milli, graph, library)
    initial_time = perf_counter()-tick
    tick = perf_counter()
    keep, upper_num, den, cert_sha = fractional_roster(coords, graph, fine, a, b)
    frac_time = perf_counter()-tick
    np.savez_compressed(roster, first=a, second=b, fractional_open=keep,
                        upper_num=upper_num, upper_den=den)
    total = len(coords)*(len(coords)-1)//2
    with summary.open('w') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('frames', 'pairs', 'stage', 'tested', 'rejected', 'remaining',
                         'remaining_sha256', 'certificate_sha256', 'seconds', 'grid_preparation_s'))
        writer.writerow((len(coords), total, 'eight_integer_matchings', total, total-len(a), len(a),
                         digest(a, b), '', initial_time, grid_time))
        writer.writerow((len(coords), total, 'full_fractional_matching', len(a),
                         np.count_nonzero(~keep), np.count_nonzero(keep),
                         digest(a[keep], b[keep]), cert_sha, frac_time, grid_time))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('library', type=Path)
    ap.add_argument('roster', type=Path)
    ap.add_argument('summary', type=Path)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    run(args.source, args.library, args.roster, args.summary, args.limit)
