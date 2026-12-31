"""Print first-stage pair decisions for one fixed-correspondence coordinate pool."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from benchmarks.consensus_groups import center_pair_bounds
from benchmarks.test_split import SEED, index
from metrictm import fit, matching_upper, score


def demo():
    # Four labeled sites; uniform expansion changes every internal distance.
    base = np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]], dtype=float)
    return np.stack([base, base + 4, 1.32*base, 4*base])


def screen(coords, d, tau):
    if (coords.ndim != 3 or coords.shape[-1] != 3 or min(coords.shape[:2]) < 2
            or not np.isfinite(coords).all() or not np.isfinite(d) or d <= 0
            or not 0 <= tau <= 1):
        raise ValueError('need finite (N,L,3) coordinates, N,L >= 2, d > 0 and 0 <= tau <= 1')
    poses, features = index(coords, SEED)
    # Use model 0 as the predeclared representative. Each spoke gets one fit.
    spokes = {(0,j): score(fit(coords[j], coords[0]), coords[0], d)
              for j in range(1,len(coords))}
    inferred = center_pair_bounds(spokes, tau)
    for i,j in combinations(range(len(coords)), 2):
        if (i,j) in inferred:
            lower, center = inferred[i,j]
            yield i,j,'accept',f'center_{center}',lower,1.0
            continue
        lower = score(poses[i], poses[j], d)
        reason = 'common_pose'
        if (i,j) in spokes and spokes[i,j] > lower:
            lower, reason = spokes[i,j], 'spoke_pose'
        upper = matching_upper(features[i], features[j], coords.shape[1], d)
        if lower >= tau:
            state = 'accept'
        elif upper < tau:
            state, reason = 'reject', 'two_site_upper'
        else:
            state, reason = 'unresolved', 'interval_contains_cutoff'
        yield i,j,state,reason,lower,upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', nargs='?', type=Path, help='NPZ with coords in Angstrom, shape (N,L,3)')
    parser.add_argument('--d', type=float, help='common distance scale in Angstrom (demo: 1)')
    parser.add_argument('--tau', default=.8, type=float)
    args = parser.parse_args()
    if args.pool is None:
        coords = demo()
    else:
        if args.d is None:
            parser.error('supply --d for your pool')
        with np.load(args.pool, allow_pickle=False) as pool:
            coords = np.asarray(pool['coords'], dtype=float)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['i','j','decision','reason','lower','upper'])
    for i,j,state,reason,lo,hi in screen(coords, 1 if args.d is None else args.d, args.tau):
        writer.writerow([i,j,state,reason,lo,hi])


if __name__ == '__main__':
    main()
