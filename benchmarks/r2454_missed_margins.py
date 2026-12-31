"""Measure how far R2454's missed positives lie from the threshold in the attained poses."""
import argparse
import csv
from fractions import Fraction
import gzip
from pathlib import Path


def run(folder, output):
    # Source score files store the sum of 22 per-site floors at precision 10^-12.
    with gzip.open(folder/'usalign_reference_scores.csv.gz','rt') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=7067:
        raise ValueError('unexpected reference set')
    missed=[]
    for row in rows:
        den=int(row['score_den'])
        if den!=22*10**12:
            raise ValueError('unexpected score lattice')
        before=max(int(row[k]) for k in ('USalign forward','USalign reverse'))
        after=max(int(row[k]) for k in ('Kabsch + 10','USalign forward + 10','USalign reverse + 10'))
        if 5*before<4*den:
            if 5*(before+22)>4*den or 5*after<4*den:
                raise ValueError('ambiguous pose or missing witness')
            missed.append((int(row['archive_i']),int(row['archive_j']),Fraction(before+22,den),Fraction(after,den)))
    if len(missed)!=1652:
        raise ValueError('reference and benchmark disagree')
    with output.open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('set statistic cutoff count'.split())
        for cutoff in ('0.800','0.795','0.790','0.780','0.770'):
            out.writerow(['missed positives','both returned pose scores strictly below',cutoff,
                          sum(u<=Fraction(cutoff) for _,_,u,_ in missed)])
        for cutoff in ('0.800','0.805','0.810','0.815','0.820'):
            out.writerow(['missed positives','a refined pose reached',cutoff,
                          sum(w>=Fraction(cutoff) for _,_,_,w in missed)])
    worst=max(missed,key=lambda r:r[3]-r[2])
    print(f'{worst[0]} {worst[1]}: both poses below {float(worst[2]):.12f}, refined pose at least {float(worst[3]):.12f}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','output'):p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.folder,a.output)
