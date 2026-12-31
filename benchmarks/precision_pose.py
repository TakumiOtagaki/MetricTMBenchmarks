"""Replay and locally refine a specific weighted proper pose with rational coordinates."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.score_precision import source_pair
from benchmarks.trimmed_whole_audit import compact_sums
from benchmarks.weight_curvature import kernel
from benchmarks.weight_pose_probe import direct_scores


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    a=cli.parse_args()
    with a.input.open() as f:r=next(csv.DictReader(f))
    i,j=map(int,(r['archive_i'],r['archive_j']))
    x,y,units=source_pair(Path('/tmp/metrictm-consensus-ref/R2454.tar.gz'),i,j)
    x,y=x.astype(object),y.astype(object);d=3*units//5
    stat=compact_sums(x,y).astype(object)
    weights=list(map(int,r['weights'].split()))
    p=list(map(int,r['quaternion'].split()))
    best=Fraction();witness=None
    for step in range(1,129):
        terms=direct_scores(x,y,d,weights,p)
        value=sum(Fraction(s,t) for s,t in terms)/len(x)
        if value>best:best=value;witness=weights,p
        fresh=[max(1,10**24*s*s//(t*t)) for s,t in terms]
        K=kernel(stat,fresh)[-1]
        eigenvalues,v=np.linalg.eigh(np.asarray(K,dtype=float))
        q=np.rint(v[:,-1]*10**13).astype(np.int64).tolist()
        if q==p and weights==fresh:break
        weights,p=fresh,q
    floor=best.numerator*10**21//best.denominator
    w,p=witness
    with a.output.open('x') as f:
        out=csv.writer(f);out.writerow('archive_i archive_j floor21 denominator weights quaternion updates'.split())
        out.writerow([i,j,floor,10**21,' '.join(map(str,w)),' '.join(map(str,p)),step])


if __name__=='__main__':main()
