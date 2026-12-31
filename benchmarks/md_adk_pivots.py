"""How many AdK threshold decisions can a few preselected frames transfer by the metric?"""
import argparse
import csv
import gzip
from math import gcd
from pathlib import Path

import numpy as np


def lcm(a,b):
    return a//gcd(a,b)*b


def fits(a,b,c):
    # sqrt(a)+sqrt(b)<=sqrt(c), for nonnegative numerators on one denominator.
    gap=c-a-b
    return gap>=0 and gap*gap>=4*a*b


def farther(a,b,c):
    # sqrt(a)-sqrt(b)>sqrt(c), with the strict boundary needed for exclusion.
    gap=a-b-c
    return gap>0 and gap*gap>4*b*c


def run(folder):
    with np.load(folder/'labels.npz') as z:
        x,y=z['i'],z['j']
        truth={t:z[f'tau_{t}'] for t in (80,90,95)}
    with gzip.open(folder/'adk_source_scores.csv.gz','rt') as f:
        lower={(int(r['i']),int(r['j'])):(int(r['lower_num']),int(r['lower_den'])) for r in csv.DictReader(f)}
    with gzip.open(folder/'adk_source_upper.csv.gz','rt') as f:
        upper={(int(r['i']),int(r['j'])):(int(r['upper_num']),int(r['upper_den'])) for r in csv.DictReader(f)}
    if any((v==0).any() for v in truth.values()):raise ValueError('Need exact all-pairs graphs')
    den=100
    for _,b in [*lower.values(),*upper.values()]:den=lcm(den,b)
    n=98
    # near[p][q] is an upper bound on D^2; far[p][q] is a lower bound.
    near=[[0]*n for _ in range(n)];far=[[0]*n for _ in range(n)]
    for (i,j),(l,d) in lower.items():
        u,v=upper[i,j]
        near[i][j]=near[j][i]=den-l*(den//d)
        far[i][j]=far[j][i]=den-u*(den//v)
        if not 0<=far[i][j]<=near[i][j]<=den:raise ArithmeticError('Inverted distance interval')
    choices=[('midpoint',[49]),('three-even',[0,49,97]),('five-even',[0,24,49,73,97]),
             ('ten-even',np.rint(np.linspace(0,97,10)).astype(int).tolist()),('all-third-frames',list(range(n)))]
    report=[]
    for name,pivots in choices:
        heldout=(name!='all-third-frames')
        for tau in (80,90,95):
            r=den*(100-tau)//100
            symmetric=[];yes=[];no=[];retained=[]
            for h,(ai,bi) in enumerate(zip(x,y)):
                a,b=int(ai),int(bi)
                if heldout and (a in pivots or b in pivots):continue
                retained.append(h)
                valid=[p for p in pivots if p!=a and p!=b]
                jeq=any(4*max(near[a][p],near[b][p])<=r for p in valid)
                jy=jeq or any(fits(near[a][p],near[b][p],r) for p in valid)
                jn=not jy and any(farther(far[a][p],near[b][p],r) or
                                  farther(far[b][p],near[a][p],r) for p in valid)
                symmetric.append(jeq);yes.append(jy);no.append(jn)
            actual=truth[tau][retained]
            if np.any(actual[yes]!=1) or np.any(actual[no]!=-1):
                raise ArithmeticError('Pivot transfer contradicts a fully audited threshold decision')
            base=np.count_nonzero(actual==1);negative=np.count_nonzero(actual==-1)
            s_y=sum(yes);s_n=sum(no)
            report.append((name,' '.join(map(str,pivots)),tau,
                           len(pivots)*(n-len(pivots)) if heldout else len(x),
                           len(retained),base,negative,sum(symmetric),s_y,s_n,len(retained)-s_y-s_n))
    with (folder/'pivot_transfer.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('policy pivot_frames tau_percent distinct_pivot_to_holdout_intervals holdout_pairs actual_positive actual_negative equal_radius_accepts asymmetric_accepts reverse_triangle_rejects left_undecided'.split())
        w.writerows(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
