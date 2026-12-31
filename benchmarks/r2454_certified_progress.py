"""CPU-time checkpoints for the 4/5 R2454 certificate pipeline."""
import argparse
import csv
import hashlib
from decimal import Decimal
from pathlib import Path
from time import process_time
from types import SimpleNamespace

import numpy as np

from benchmarks.complete_threshold import pool
from benchmarks.curvature_benchmark import load_kernel
from benchmarks.fractional_audit import rounded_coordinate
from benchmarks.fractional_certified import warm
from benchmarks.fractional_inline import shared_hits, separate_hits
from benchmarks.rigid_pilot import load_cutoff
from benchmarks.stationary_cover import StationaryCover
from benchmarks.test_split import SEED


def grids(decimals):
    values = [Decimal(str(value)) for value in decimals.flat]
    arrays = {'coords': decimals.astype(float), 'decimals': decimals}
    for name, unit in [('coarse', 10**4), ('medium', 10**5), ('fine', 10**6)]:
        array = np.fromiter((rounded_coordinate(v, unit) for v in values), dtype=np.int64,
                            count=len(values))
        arrays[name] = array.reshape(decimals.shape)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'roster', 'rigid', 'rotation', 'curvature', 'stationary', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--reference', type=Path, help='Historical local-index pair labels for independent verification')
    args = parser.parse_args()
    ids = np.loadtxt(args.roster, dtype=int)
    if args.cache.suffix == '.npz':
        with np.load(args.cache) as archive:
            np.testing.assert_array_equal(ids, archive['ids'])
            decimals = archive['decimals']
    else:
        from benchmarks.fractional_source_grids import archived_decimals
        models = {}
        for key, rows in archived_decimals('R2454', args.cache, set(map(str, ids))):
            if key in models:
                raise ValueError(f'duplicate source model {key}')
            models[key] = rows
        decimals = np.array([models[str(i)] for i in ids])
    if len(set(ids)) != 1000 or decimals.shape != (1000, 22, 3):
        raise ValueError('expected the fixed R2454 1,000-model roster')
    rigid = load_cutoff(args.rigid)
    curvature = load_kernel(args.curvature)
    stationary = StationaryCover(args.stationary)
    config = SimpleNamespace(rotation_kernels=args.rotation, rotation_nodes=1500, rotation_depth=9,
                             translation_splits=1, curvature_max_sites=192, curvature_nodes=256,
                             stationary_nodes=8000, stationary_depth=19, nodes=10000,
                             coarse_depth=23, fine_nodes=300000, fine_depth=25, mode=4, multistart=False)

    warm()
    dummy = np.zeros((2,4,3), np.int64)
    ix = np.array([0])
    shared_hits(dummy, ix, ix, 3000)
    separate_hits(dummy, ix, ix, np.array([[0,0,0,32768]]), dummy[0,:1,:], 3000)

    positives = exclusions = 0
    checkpoints = [(0., 0, 0, 'start')]

    def record(phase, newly_positive, newly_excluded):
        nonlocal positives, exclusions
        positives += newly_positive
        exclusions += newly_excluded
        checkpoints.append((process_time() - start, positives, exclusions, phase))

    start = process_time()
    arrays = grids(decimals)
    ii, jj, states, *_ = pool(arrays, SEED, False, rigid, config, stationary=stationary,
                              curvature=curvature, progress=record)
    record('complete', 0, 0)
    if (np.sum(states == 1), np.sum(states == -1)) != (positives, exclusions):
        raise AssertionError('checkpoint totals disagree with pair labels')
    if args.reference:
        with args.reference.open() as f:
            refs = csv.DictReader(f)
            for i,j,state in zip(ii,jj,states):
                ref = next(refs)
                if (ref['target'], int(ref['i']), int(ref['j']), ref['label']) != (
                        'R2454', i, j, {1:'A', -1:'R', 0:'U'}[state]):
                    raise ValueError(f'reference mismatch for archive models {ids[i]} and {ids[j]}')
            if next(refs,None) is not None:
                raise ValueError('unused reference pair')
    digest = hashlib.sha256()
    for i,j,state in zip(ii,jj,states):
        label = {1: "A", -1: "R", 0: "U"}[state]
        digest.update(f"{ids[i]},{ids[j]},{label}\n".encode())
    expected = '860b0d9041d55b253036a9efd86af09ef4bfd4c92ad3e45721c22f318d5906d6'
    if digest.hexdigest() != expected:
        raise ValueError('pair labels or archive identifiers differ from the frozen reference')
    print(f'{len(states)} archive-ID pair labels, sha256 {digest.hexdigest()}')
    with args.output.open('x') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(('cpu_s', 'positives', 'exclusions', 'phase'))
        writer.writerows((f'{t:.9f}', a, r, phase) for t,a,r,phase in checkpoints)


if __name__ == '__main__':
    main()
