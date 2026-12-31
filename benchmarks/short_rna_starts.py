"""Counterexample search on all complete Level 1 pools with 5--10 RNA sites."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import scale_interval
from benchmarks.long_rna_pools import load_pool
from benchmarks.massivefold_start_control import scan
from benchmarks.test_split import rna_scale


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','extracted','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    with (args.out/'summary.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('target L models pairs single_hits retested new_verified'.split())
        for fasta in sorted((args.data/'RNA3D_decoys/level1/fasta').glob('*.fasta')):
            length = len(''.join(fasta.read_text().splitlines()[1:]))
            if not 5 <= length <= 10:
                continue
            target = fasta.stem
            xyz,manifest = load_pool(args.data,args.extracted,target)
            names = dict((n,m) for _,n,m,*_ in reversed(manifest))
            ids = np.arange(len(xyz))
            stats = scan(xyz,ids,[names[i] for i in ids],rna_scale(length),Fraction(scale_interval(length)[0],10000),
                         args.out/(target+'.csv'))
            w.writerow([target,length,*stats.values()])
            f.flush()


if __name__ == '__main__':
    main()
