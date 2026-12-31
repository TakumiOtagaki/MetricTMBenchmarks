"""Exact trimmed-subset rigid least-squares exclusions for eight C3′ sites."""
import itertools
from fractions import Fraction

import numpy as np

from benchmarks.md_exact_residual import DYADIC


def trimmed_allowance(length, dropped, cutoff):
    budget = length*(1-cutoff)
    if not 0 <= dropped < length or dropped+1 <= budget:
        raise ValueError('No finite allowance for this number of dropped sites')
    return max((k-dropped)*budget/(k-budget) for k in range(dropped+1, length+1))


def positive_definite(entries):
    """Signs of all leading principal minors, by fraction-free elimination."""
    a = [list(map(int, row)) for row in entries]
    previous = 1
    for k in range(3):
        pivot = a[k][k]
        if pivot <= 0:
            return False
        for i in range(k+1, 4):
            for j in range(i, 4):
                value = (pivot*a[i][j]-a[i][k]*a[k][j])//previous
                a[i][j] = a[j][i] = value
        previous = pivot
    return a[3][3] > 0


def impossible_subset(x, y, ids, allowance, units_per_angstrom=DYADIC):
    """Prove min_{R,t} sum_{i in ids} ||x_i R+t-y_i||² > allowance Å²."""
    a, b = x[ids], y[ids]
    m = len(ids)
    sa, sb = a.sum(axis=0), b.sum(axis=0)
    energy = m*((a*a+b*b).sum()) - sa@sa - sb@sb
    h = m*(a.T@b)-np.outer(sa, sb)
    trace = h.trace()
    quat = np.empty((4, 4), dtype=object)
    quat[0, 0] = trace
    quat[0, 1:] = quat[1:, 0] = [h[1,2]-h[2,1], h[2,0]-h[0,2], h[0,1]-h[1,0]]
    quat[1:, 1:] = h + h.T - np.eye(3, dtype=object)*trace
    # Horn gives the exact minimum in ticks² as (energy - 2*lambda_max(quat))/m.
    threshold = allowance.numerator*m*units_per_angstrom**2
    matrix = (energy*allowance.denominator-threshold)*np.eye(4, dtype=object)
    matrix -= (2*allowance.denominator)*quat
    return positive_definite(matrix)


SITES = np.arange(8)
SUBSETS7 = [SITES[SITES != i] for i in SITES]
SUBSETS6 = {pair: SITES[~np.isin(SITES, pair)] for pair in itertools.combinations(range(8), 2)}
ALLOWED7 = trimmed_allowance(8, 1, Fraction(4, 5))*Fraction(9, 100)
ALLOWED6 = trimmed_allowance(8, 2, Fraction(4, 5))*Fraction(9, 100)


def excluded(x, y, units_per_angstrom=DYADIC):
    """Check all nested possible seven- then six-site inlier subsets."""
    eligible = [i for i, ids in enumerate(SUBSETS7) if not impossible_subset(x, y, ids, ALLOWED7, units_per_angstrom)]
    if not eligible:
        return 'seven'
    tried = set()
    for i in eligible:
        for j in range(8):
            pair = tuple(sorted((i,j)))
            if i == j or pair in tried:
                continue
            tried.add(pair)
            if not impossible_subset(x, y, SUBSETS6[pair], ALLOWED6, units_per_angstrom):
                return None
    return 'six'
