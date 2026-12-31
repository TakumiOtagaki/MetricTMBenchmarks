"""Compare framework alone, all-pair IRLS, and their cascade at pair-label level."""
import argparse
import csv
from fractions import Fraction
import hashlib
from pathlib import Path

import numpy as np

from benchmarks.threshold_kabsch import compile_exclusion, timed_run


def digest(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    exclude = compile_exclusion()
    with args.output.open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target tau arm accepted excluded open pair_fits weight_updates cpu_s accepted_sha256 excluded_sha256'.split())
        for target in ('7PTK','7PTL','7PTQ','7PTS','7QDU'):
            with np.load(args.cache/(target+'.npz')) as pool:
                xyz,grid = pool['xyz'],pool['grid']
            for tau in map(Fraction,('0.6','0.7','0.8')):
                rows = {}
                for arm in ('framework','kabsch','combined'):
                    accepted,excluded,fits,updates,cpu = timed_run(
                        xyz,grid,tau,arm != 'kabsch',exclude,pair_fits=arm != 'framework')
                    rows[arm] = (accepted,excluded)
                    w.writerow([target,str(tau),arm,int(accepted.sum()),int(excluded.sum()),
                                int((~(accepted|excluded)).sum()),fits,updates,cpu,digest(accepted),digest(excluded)])
                fw_pos,fw_neg = rows['framework']
                fit_pos,_ = rows['kabsch']
                hit,neg = rows['combined']
                if np.any(fw_neg & fit_pos) or not np.array_equal(fw_neg,neg) or not np.array_equal(fw_pos|fit_pos,hit):
                    raise ArithmeticError('cascade differs from union of separate runs')
                f.flush()


if __name__ == '__main__':
    main()
