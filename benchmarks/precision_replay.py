"""Independently verify a rational upper cutoff on a specific original structure pair."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import benchmarks.weight_curvature as source
from benchmarks.score_precision import source_pair


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    cli.add_argument('i',type=int);cli.add_argument('j',type=int)
    cli.add_argument('thresholds',type=Fraction,nargs='+')
    cli.add_argument('--levels',type=int,default=16384)
    cli.add_argument('--grid-factor',type=int,default=1,
                     help='exact positive rescaling; increases precision of radius enclosures')
    cli.add_argument('--eigen-divisor',type=int,default=10**13)
    cli.add_argument('--quaternion-scale',type=int,default=10**8)
    cli.add_argument('--direct-threshold',action='store_true',help='test the weighted cutoff via exact positive definiteness before enclosing eigenvalues')
    cli.add_argument('--cap',type=int,default=40000)
    a=cli.parse_args()
    x,y,units=source_pair(Path('/tmp/metrictm-consensus-ref/R2454.tar.gz'),a.i,a.j)
    if not 1<=a.grid_factor<=10**5 or not 256<=a.levels<=2**30:
        raise ValueError('scaling exceeds the verified range of distance arrays')
    x,y=x.astype(object)*a.grid_factor,y.astype(object)*a.grid_factor
    units*=a.grid_factor
    n=len(x)
    source.Q=a.levels
    source.EIGEN_SHIFT_DIVISOR=a.eigen_divisor
    source.QUATERNION_SCALE=a.quaternion_scale
    source.DIRECT_THRESHOLD_CHECK=a.direct_threshold
    with a.output.open('x') as f:
        w=csv.writer(f);w.writerow('archive_i archive_j threshold levels grid_factor eigen_divisor quaternion_scale direct_threshold cap negative boxes leaves pending seconds'.split())
        for tau in a.thresholds:
            tick=perf_counter()
            done,nodes,leaves,pending,_=source.solve(x,y,3*units//5,0,[0]*n,[1]*n,1,a.cap,
                                                     adaptive=True,geometry=True,
                                                     tau_num=tau.numerator,tau_den=tau.denominator)
            w.writerow([a.i,a.j,str(tau),a.levels,a.grid_factor,a.eigen_divisor,a.quaternion_scale,int(a.direct_threshold),a.cap,done,nodes,leaves,pending,perf_counter()-tick]);f.flush()


if __name__=='__main__':main()
