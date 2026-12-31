"""Branch on a supporting slope of the sorted residual cumulative-energy curve."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np


UNIT = 10**10


def hull_segments(e):
    hull = []
    for k in range(len(e)):
        while len(hull) >= 2:
            i, j = hull[-2:]
            if (e[j] - e[i]) * (k-j) <= (e[k] - e[j]) * (j-i):
                break
            hull.pop()
        hull.append(k)
    return list(zip(hull, hull[1:]))


def classify(curve, denominator, node_cap=10000):
    """Return reject, feasible or open at tau=4/5. Energies have common denominator."""
    original = tuple(map(int, curve))
    den = int(denominator)
    n = len(curve) - 1
    if den <= 0 or n <= 0 or original[0] != 0 or any(a > b for a,b in zip(original,original[1:])):
        raise ValueError('a nondecreasing nonnegative curve starting at zero is required')
    stack = [original]
    visited = 0
    unresolved = False
    while stack and visited < node_cap:
        e = stack.pop()
        visited += 1
        if e[0] > 0:
            continue
        pieces = hull_segments(e)
        lower = sum(UNIT * (b-a) * (e[b]-e[a]) // (den*(b-a)+e[b]-e[a]) for a,b in pieces)
        if 5*lower > n*UNIT:
            continue
        # Construct a sorted vector that actually meets every input constraint.
        witness = []
        cumulative = 0
        gap, anchor = 0, None
        for a,b in pieces:
            span, rise = b-a, e[b]-e[a]
            slope_ceil = (rise + span - 1)//span
            for k in range(a+1,b+1):
                g = (e[k]-e[a])*span - (k-a)*rise
                if anchor is None or g*anchor[2] > gap*span:
                    gap, anchor = g, (k,rise,span)
                val = max(slope_ceil, witness[-1] if witness else 0, e[k]-cumulative)
                witness.append(val)
                cumulative += val
        upper = sum((UNIT*z + den+z-1)//(den+z) for z in witness)
        if 5*upper <= n*UNIT:
            return 'feasible',visited,witness
        if not gap:
            exact = sum(Fraction((b-a)*(e[b]-e[a]), den*(b-a)+e[b]-e[a]) for a,b in pieces)
            if 5*exact <= n:
                return 'feasible',visited,[Fraction(e[b]-e[a],b-a) for a,b in pieces for _ in range(b-a)]
            continue
        # At j the graph of any feasible cumulative energy has a supporting
        # slope. Compare it to the present secant, then extend one half-line.
        j,rise,span = anchor
        children = []
        for right in (False, True):
            new = list(e)
            indices = range(j+1,n+1) if right else range(j)
            for k in indices:
                new[k] = max(new[k], e[j] + (k-j)*rise//span)
            for k in range(1,n+1):
                new[k] = max(new[k],new[k-1])
            child = tuple(new)
            if child == e:
                unresolved = True
            elif not child[0]:
                children.append(child)
        stack.extend(children)
    return ('open' if stack or unresolved else 'reject'), visited, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('input',type=Path)
    parser.add_argument('--cap',type=int,default=10000)
    args=parser.parse_args()
    with gzip.open(args.input,'rt') as src,gzip.open(args.out,'xt',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['i','j','archive_i','archive_j','prior_upper','status','nodes','seconds','witness'])
        for row in csv.DictReader(src):
            e=np.fromstring(row['curve'],sep=' ')
            scale=10**8
            curve=[max(0,int(v*scale)) for v in e]
            for k in range(1,len(curve)):
                curve[k]=max(curve[k],curve[k-1])
            tick=perf_counter()
            status,nodes,witness=classify(curve,scale,args.cap)
            w.writerow([row['i'],row['j'],row['archive_i'],row['archive_j'],row['upper'],status,
                        nodes,perf_counter()-tick,' '.join(map(str,witness))])
            out.flush()


if __name__=='__main__':
    main()
