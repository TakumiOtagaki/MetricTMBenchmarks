"""Recompute saved poses directly on the archived CIF decimals, checking both input orders."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import scale_interval
from benchmarks.cif_trace import read_trace
from benchmarks.test_split import fit, rna_scale, sites
from benchmarks.verify_witnesses import replay


def refit(x, y, scale):
    pose = fit(x,y,np.ones((1,len(x[0]),1)))
    for _ in range(2000):
        pose = fit(x,y,sites(pose,y,scale)[:,:,None]**2)
    return sites(pose,y,scale).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','extracted','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    with (args.out/'summary.csv').open() as f:
        targets = list(csv.DictReader(f))
    with (args.out/'source-replay.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target i j forward2000 reverse2000 exact_lower_num exact_lower_den'.split())
        for t in targets:
            name = t['target']
            seq = ''.join((args.data/'RNA3D_decoys/level1/fasta'/(name+'.fasta')).read_text().splitlines()[1:])
            with (args.out/(name+'.csv')).open() as g:
                for pair in csv.DictReader(g):
                    dec,xyz = [],[]
                    for tag in ('model_i','model_j'):
                        _,source,array = read_trace((args.extracted/pair[tag]).read_bytes(),seq)
                        dec.append([[Fraction(v) for v in point] for point in source])
                        xyz.append(array[None])
                    floor = replay(*dec,pair,Fraction(scale_interval(len(seq))[0],10000))
                    if floor < Fraction(4,5) or floor != Fraction(int(pair['lower_num']),int(pair['lower_den'])):
                        raise ArithmeticError('source replay disagrees')
                    d = rna_scale(len(seq))
                    w.writerow([name,pair['i'],pair['j'],refit(*xyz,d),refit(*reversed(xyz),d),floor.numerator,floor.denominator])


if __name__ == '__main__':
    main()
