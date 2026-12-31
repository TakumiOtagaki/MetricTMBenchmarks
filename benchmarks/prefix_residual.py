"""Exclude a TM threshold using all trimmed SSE bounds on a single sorted residual vector."""
import argparse
import csv
import gzip
from math import floor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit


@njit(cache=True)
def _reachable(targets, energies, budget):
    """State (b,p) is the largest attainable prefix energy at cost <=p and last bin <=b."""
    bins = energies.size
    previous = np.zeros((bins, budget + 1), np.int64)
    current = np.empty_like(previous)
    cap = targets.max()
    for k in range(1, len(targets)):
        for b in range(bins):
            for p in range(budget + 1):
                value = -1 if b == 0 else current[b - 1, p]
                if p >= b:
                    old = previous[b, p - b]
                    if old >= 0:
                        proposed = min(cap, old + energies[b])
                        if proposed >= targets[k] and proposed > value:
                            value = proposed
                current[b, p] = value
        if current[-1, -1] < 0:
            return False
        previous, current = current, previous
    return True


def reachable(curve, denominator, bins, budget):
    """Integer curve supplies SSE lower numerators at sizes 0,...,n.

    A False answer proves that sum Q(r_i/d) exceeds budget/bins when budget
    is the floor of bins times the desired cutoff on summed site losses.
    """
    curve = list(map(int, curve))
    denominator, bins, budget = int(denominator), int(bins), int(budget)
    if len(curve) < 2 or curve[0] != 0 or min(curve) < 0:
        raise ValueError('the nonnegative trimmed energy curve must begin at zero')
    if bins < 2 or denominator <= 0 or not 0 <= budget <= bins * (len(curve) - 1):
        raise ValueError('invalid scale, resolution, or loss budget')
    cap = max(curve)
    if 2 * cap >= 2**63:
        raise OverflowError('energy addition outside safe int64 range')
    energy = []
    for b in range(bins - 1):
        top = denominator * (b + 1)
        bottom = bins - b - 1
        energy.append(min(cap, (top + bottom - 1) // bottom))
    energy.append(cap)
    return bool(_reachable(np.array(curve, np.int64), np.array(energy, np.int64), budget))


def audit_rows(args):
    reachable([0, 0], 1, 2, 1)
    with gzip.open(args.input, 'rt') as inp, gzip.open(args.out, 'xt', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['i', 'j', 'archive_i', 'archive_j', 'prior_upper', 'prior_rejected',
                         'rejected', 'first_bins', 'seconds'])
        for r in csv.DictReader(inp):
            energy = np.fromstring(r['curve'], sep=' ')
            n = len(energy) - 1
            prior = float(r['upper'])
            # This run starts with float curves. A true-source replay supplies
            # independently verified integer numerators and d_hi^2 instead.
            scale = 10**8
            curve = [max(0, floor(float(e) * scale)) for e in energy]
            tick = perf_counter()
            first = 0
            for bins in args.bins:
                if not reachable(curve, scale, bins, n * bins // 5):
                    first = bins
                    break
            writer.writerow([r['i'], r['j'], r['archive_i'], r['archive_j'], prior,
                             int(prior < .8), int(first != 0), first, perf_counter() - tick])
            out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('--bins', type=int, nargs='+', default=[64, 256, 512])
    audit_rows(parser.parse_args())


if __name__ == '__main__':
    main()
