"""Enumerate scalar weight boxes and replay positive protein controls."""
import argparse
import csv
import gzip
import itertools
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmarks.protein_weight_mass import Pool,min_mean,linear_range
from benchmarks.protein_score_transfer import profile_table,S,P
from benchmarks.external_protein_graph import bracket

def scalar():
    rng=np.random.default_rng(61207)
    for _ in range(200):
        n=int(rng.integers(2,7));v=[int(t) for t in rng.integers(-120,121,n)]
        order=sorted(range(n),key=v.__getitem__);lo=[int(t) for t in rng.integers(0,3,n)]
        ex=[int(t) for t in rng.integers(0,4,n)];hi=[i+j for i,j in zip(lo,ex)]
        if not sum(hi):continue
        m=int(rng.integers(max(1,sum(lo)),sum(hi)+1));vals=[];dots=[]
        for w in itertools.product(*[range(a,b+1) for a,b in zip(lo,hi)]):
            if sum(w)<m:continue
            value=sum(a*b for a,b in zip(w,v));vals.append(Fraction(value,sum(w)));dots.append(value)
        lower=min_mean(v,order,lo,ex,m);upper=-min_mean([-q for q in v],reversed(order),lo,ex,m)
        assert min(vals).__floor__()==lower and max(vals).__ceil__()==upper
        assert linear_range(v,order,hi,ex,sum(hi)-m)==(min(dots),max(dots))
    tab=profile_table()
    for _ in range(20000):
        a=Fraction(int(rng.integers(0,40000)),S);t=Fraction(int(rng.integers(0,16000)),S)
        gap=1/(1+t*t)-1/(1+(t+a)**2)
        assert gap*P<=int(tab[min(a.numerator*S//a.denominator,len(tab)-1)])

def controls(source,dest):
    scalar()
    with (dest/'weight_controls.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('pool i j certified_pose_lower_num lower_den cutoff_num cutoff_den excluded rounds seconds'.split())
        for z in sorted(source.glob('*.npz')):
            p=Pool(np.load(z));rows=bracket(dest/(z.stem+'.brackets.csv.gz'))
            ids=np.random.default_rng(2801).permutation(len(rows))[:40]
            for k in ids:
                r=rows[k];i,j=int(r['i']),int(r['j']);lo=Fraction(int(r['lower_num']),int(r['lower_den']))
                tau=Fraction(int(lo*10**6),10**6);clock=perf_counter()
                flag,rounds,_=p.prepare(i,j).query(tau)
                if flag:raise ArithmeticError('excluded a source-certified feasible pose')
                w.writerow([z.stem,i,j,lo.numerator,lo.denominator,tau.numerator,tau.denominator,int(flag),rounds,perf_counter()-clock])
            f.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();controls(a.source,a.dest)
