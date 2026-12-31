"""Run the same long-RNA comparisons at user-selected rational cutoffs."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.long_rna_assignment import run as assign
from benchmarks.long_rna_pools import load_pool, run
from benchmarks.long_rna_replay import replay, source_grid


def cutoff(s):
    value = Fraction(s)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError('tau must be between zero and one')
    return value


def compare(xyz, taus, target, writer):
    _, baseline, cpu = run(xyz, False)
    for tau in taus:
        labels, fits, elapsed = run(xyz, True, float(tau))
        accepted = (labels == 'A') | (fits >= float(tau))
        rejected = labels == 'R'
        single = baseline >= float(tau)
        if np.any(single & ~accepted) or np.any(single & rejected):
            raise ArithmeticError('lost an attained positive')
        writer.writerow([target, str(tau), len(labels), int(single.sum()), int(accepted.sum()),
                         int(rejected.sum()), int((labels=='O').sum()), int((~(accepted|rejected)).sum()),
                         cpu, elapsed])


class DecidedPairs(set):
    def writerow(self, row):
        self.add((row[1], row[2]))


def certify(grid, xyz, taus, target, writer):
    for tau in taus:
        decided = DecidedPairs()
        _, count, accepted, first, _, _ = replay(target, grid, xyz, decided, tau)
        remaining = sorted(set(combinations(range(len(xyz)), 2)) - decided)
        exclusions = []
        for full in (False, True):
            decided.clear()
            _, removed, _, _ = assign(grid, target, remaining, decided, full, tau)
            exclusions.append(removed)
            remaining = [pair for pair in remaining if pair not in decided]
        if accepted + first + sum(exclusions) + len(remaining) != count:
            raise ArithmeticError('certificate counts disagree')
        writer.writerow([target,str(tau),count,accepted,first,*exclusions,len(remaining)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('data','extracted','out'):
        p.add_argument(arg,type=Path)
    p.add_argument('--tau',type=cutoff,nargs='+',default=list(map(cutoff,['0.5','0.6','0.7','0.8'])))
    p.add_argument('--certify', action='store_true', help='replay integer bounds and apply fractional assignments')
    p.add_argument('--models', type=int, help='use a seeded subset of this many traces per target')
    args = p.parse_args()
    with args.out.open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        if args.certify:
            writer.writerow('target tau pairs accept fixed_match_reject block_reject full_reject open'.split())
        else:
            writer.writerow('target tau pairs single_hits accepted match_reject fit_needed open single_cpu_s screen_fit_cpu_s'.split())
        for target in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
            xyz, manifest = load_pool(args.data,args.extracted,target)
            ids = np.arange(len(xyz))
            if args.models is not None:
                if not 2 <= args.models <= len(xyz):
                    p.error('--models must be between 2 and the number of distinct traces')
                ids = np.sort(np.random.default_rng(1215).choice(len(xyz), args.models, replace=False))
            if args.certify:
                models = [dict(target=t,trace_id=n,member=m) for t,n,m,*_ in manifest]
                grid,_ = source_grid(args.data,args.extracted,target,models)
                certify(grid[ids],xyz[ids],args.tau,target,writer)
            else:
                compare(xyz[ids],args.tau,target,writer)
            f.flush()


if __name__ == '__main__':
    main()
