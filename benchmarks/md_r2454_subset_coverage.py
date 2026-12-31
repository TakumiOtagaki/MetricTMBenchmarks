"""Exact probability that a uniform subpool contains any archive-wide seven-model group."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path


def run(groups,out):
    with groups.open() as f:members=[set(map(int,r['members'].split())) for r in csv.DictReader(f)]
    signs={}
    for k in range(1,len(members)+1):
        for batch in combinations(members,k):
            count=len(set.union(*batch));signs[count]=signs.get(count,0)+(-1)**(k+1)
    signs={m:v for m,v in signs.items() if v}
    if signs!={7:3,8:-1,9:-1}:raise ValueError('Maximum groups have different overlaps')
    def probability(n,N):
        return sum(sign*Fraction(comb(n,m),comb(N,m)) for m,sign in signs.items())
    def first(tau,N):
        a,b=0,N
        while a<b:
            mid=(a+b)//2
            if probability(mid,N)>=tau:b=mid
            else:a=mid+1
        return a
    with out.open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('pool models sampling_rule sample_size probability_numerator probability_denominator probability'.split())
        for name,N in [('full pool',9045),('AF3 configurations',8040)]:
            for label,n in [('fixed',1000),('fixed',1005),('fixed',5421),
                            ('first size with probability >= 0.5',first(Fraction(1,2),N)),
                            ('first size with probability >= 0.95',first(Fraction(19,20),N))]:
                val=probability(n,N);w.writerow((name,N,label,n,val.numerator,val.denominator,float(val)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('groups',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.groups,a.out)
