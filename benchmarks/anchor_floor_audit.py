"""Rational two-site lower bounds on the exact three-decimal model-to-native inputs."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import scale_interval
from benchmarks.fractional_pilot import groups
from benchmarks.residual_cut import distance_floors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','natives','output'):p.add_argument(key,type=Path)
    a=p.parse_args()
    with a.output.open('x') as out, np.load(a.natives) as refs:
        w=csv.writer(out,lineterminator='\n')
        w.writerow('target model i j gap_upper lower_num lower_den'.split())
        for target,models in sorted(groups().items()):
            y=np.rint(np.round(refs[target],3)*10000).astype(np.int64)
            ref=distance_floors(y);L=len(y);d=scale_interval(L)[0]; ii,jj=np.triu_indices(L,1)
            for k,r in enumerate(models):
                x=np.rint(np.round(np.load(a.cache/(r['sha256']+'.npy')),3)*10000).astype(np.int64)
                gaps=abs(distance_floors(x)[ii,jj]-ref[ii,jj])+1
                edge=int(gaps.argmin());g=int(gaps[edge])
                centered=Fraction(8*d*d,4*d*d+g*g)
                at_one=1+Fraction(d*d,d*d+g*g)
                lo=max(centered,at_one)/L
                w.writerow([target,k,int(ii[edge]),int(jj[edge]),g,lo.numerator,lo.denominator])
