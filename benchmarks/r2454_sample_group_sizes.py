"""Bound the probability that a uniform R2454 subsample contains a k-clique."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
from itertools import combinations
from math import comb
from pathlib import Path

from benchmarks.r2454_sample_edge_counts import inclusion


def cliques(edges):
    higher=defaultdict(set)
    for a,b in edges:
        higher[min(a,b)].add(max(a,b))
    groups=defaultdict(list)

    def extend(prefix, candidates):
        for v in candidates:
            group=(*prefix,v)
            if len(group)>1:
                groups[len(group)].append(group)
            extend(group,candidates & higher[v])

    extend((),set(higher) | {v for _,v in edges})
    return groups


def overlap_histogram(groups, k):
    # The j-subsets common to two k-cliques contribute binom(t,j)
    # if they share t vertices. Recover the exact overlap counts downwards.
    hist=[0]*k
    for j in range(k-1,-1,-1):
        freq=Counter(s for g in groups for s in combinations(g,j))
        hist[j]=sum(comb(v,2) for v in freq.values())-sum(comb(t,j)*hist[t] for t in range(j+1,k))
    if sum(hist)!=comb(len(groups),2) or min(hist)<0:
        raise ArithmeticError('overlap count inconsistent')
    return hist


def bounds(N,n,m,k,hist):
    mean=m*inclusion(n,N,k)
    second_pairs=sum(count*inclusion(n,N,2*k-j) for j,count in enumerate(hist))
    lo=max(Fraction(0),mean-second_pairs)
    if mean:
        lo=max(lo,mean**2/(mean+2*second_pairs))
    hi=min(Fraction(1),mean)
    return mean,lo,hi


def avoidance_coefficients(groups):
    # Disjoint vertex components multiply as polynomials in the union size.
    components=[]
    for group in groups:
        union=set(group)
        rest=[]
        for existing in components:
            if union & existing:
                union.update(existing)
            else:
                rest.append(existing)
        components=rest+[union]
    total=Counter({0:1})
    for component in components:
        bit={v:1<<i for i,v in enumerate(sorted(component))}
        signed={0:1}
        for group in groups:
            if group[0] not in component:continue
            mask=sum(bit[v] for v in group)
            nxt=signed.copy()
            for old,coef in signed.items():
                key=old|mask
                nxt[key]=nxt.get(key,0)-coef
            signed={s:v for s,v in nxt.items() if v}
        coef=Counter()
        for mask,value in signed.items():
            coef[bin(mask).count('1')]+=value
        product=Counter()
        for a,v in total.items():
            for b,w in coef.items():
                product[a+b]+=v*w
        total=product
    return total


def probability(N,n,coef):
    return 1-sum(weight*inclusion(n,N,j) for j,weight in coef.items())


def validate():
    edges=[(0,1),(1,2),(0,2),(0,3),(1,3),(2,3),(1,4),(2,4)]
    for k,groups in cliques(edges).items():
        hist=overlap_histogram(groups,k)
        coef=avoidance_coefficients(groups)
        for n in range(7):
            mean,lo,hi=bounds(6,n,len(groups),k,hist)
            counts=[sum(set(g)<=set(s) for g in groups) for s in combinations(range(6),n)]
            truth=Fraction(sum(v>0 for v in counts),len(counts))
            if Fraction(sum(counts),len(counts))!=mean or not lo<=truth<=hi or probability(6,n,coef)!=truth:
                raise ArithmeticError('failed enumeration check')


def run(file,N,output):
    validate()
    with gzip.open(file,'rt') as f:
        edges=[(int(r['archive_i']),int(r['archive_j'])) for r in csv.DictReader(f)]
    groups=cliques(edges)
    if len(groups[7])!=3 or max(groups)!=7:
        raise ValueError('graph changed')
    with output.open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('models sample k number_of_k_cliques mean_cliques mean_num mean_den probability_lower probability_upper lower_num lower_den upper_num upper_den probability_exact exact_num exact_den minimum_n_for_half'.split())
        for k in sorted(groups):
            gs=groups[k];hist=overlap_histogram(gs,k)
            coef=avoidance_coefficients(gs) if k>=6 else None
            half=''
            if coef:
                low,high=0,N
                while high-low>1:
                    mid=(low+high)//2
                    if 2*probability(N,mid,coef)>=1:high=mid
                    else:low=mid
                half=high
            for n in (250,500,1000,2000,4000,8000,N):
                mean,lo,hi=bounds(N,n,len(gs),k,hist)
                exact=probability(N,n,coef) if coef else None
                if exact is not None and not lo<=exact<=hi:
                    raise ArithmeticError('exact probability outside moment bounds')
                out.writerow((N,n,k,len(gs),float(mean),mean.numerator,mean.denominator,float(lo),float(hi),
                              lo.numerator,lo.denominator,hi.numerator,hi.denominator,
                              float(exact) if exact is not None else '',exact.numerator if exact is not None else '',
                              exact.denominator if exact is not None else '',half))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path);p.add_argument('output',type=Path);p.add_argument('--N',type=int,default=9045)
    a=p.parse_args();run(a.file,a.N,a.output)
