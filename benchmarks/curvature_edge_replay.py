"""Check score-space decisions with independent Python integer arithmetic."""
import argparse
import csv
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.weight_curvature import solve
from benchmarks.weight_pose_probe import direct_scores


def positive_pose(x,y,weights,p,d):
    """Floor a replayed pose score at the source with coordinate errors of half a tick."""
    terms=direct_scores(x.astype(object),y.astype(object),d,weights,p)
    den=sum(weights)*sum(a*a for a in p)
    eps=isqrt(3*den*den)+1
    result=Fraction()
    for a,b in terms:
        upper=isqrt(b-a)+1+eps
        result+=Fraction(a,a+upper**2)
    return result/len(x)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sample-neg',type=int,default=80)
    parser.add_argument('--cap',type=int,default=4096)
    parser.add_argument('--seed',type=int,default=20261210)
    a=parser.parse_args()
    with a.input.open() as f:
        last={int(r['flat']):r for r in csv.DictReader(f)}
    negatives=[h for h,r in last.items() if r['answer']=='R']
    chosen=np.random.default_rng(a.seed).choice(negatives,min(len(negatives),a.sample_neg),replace=False)
    picked=sorted(list(chosen)+[h for h,r in last.items() if r['answer']=='A'])
    with np.load('/tmp/metrictm-md/R2454_full_grids.npz') as f:
        g,ids=f['rigid'],f['model_id']
        assert str(f['source_sha256'])=='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685'
    by={int(v):i for i,v in enumerate(ids)}
    with a.output.open('x') as f:
        w=csv.writer(f);w.writerow('flat archive_i archive_j native python nodes seconds'.split())
        for h in picked:
            row=last[h]
            si,sj=int(row['archive_i']),int(row['archive_j']);i,j=by[si],by[sj]
            if h!=i*(2*len(g)-1-i)//2+j-i-1:raise ValueError('wrong original index')
            start=perf_counter()
            if row['answer']=='A':
                num=positive_pose(g[i],g[j],list(map(int,row['weights'].split())),
                                  list(map(int,row['quaternion'].split())),180000)
                if num<Fraction(4,5):raise ValueError('invalid positive')
                out,n='A',0
            else:
                out,n,*rest=solve(g[i],g[j],180000,1,[0]*22,[1]*22,1,a.cap,adaptive=True,geometry=True)
                out='R' if out else 'U'
            w.writerow([h,si,sj,row['answer'],out,n,perf_counter()-start]);f.flush()


if __name__=='__main__':main()
