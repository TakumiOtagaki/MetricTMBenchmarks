"""Exact first and second moments of the edge count in a uniform induced subgraph."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
from itertools import combinations
from math import comb, sqrt
from pathlib import Path

import numpy as np


def inclusion(n, N, k):
    return Fraction(comb(n,k),comb(N,k)) if n>=k and N>=k else Fraction(0)


def moments(N, edges, n):
    if not 0<=n<=N:
        raise ValueError('invalid sample size')
    m=len(edges)
    deg=Counter(k for edge in edges for k in edge)
    adjacent=sum(comb(d,2) for d in deg.values())
    disjoint=comb(m,2)-adjacent
    mean=m*inclusion(n,N,2)
    second=mean+2*adjacent*inclusion(n,N,3)+2*disjoint*inclusion(n,N,4)
    return mean,second-mean**2,adjacent,disjoint


def check_small_graph():
    edges=[(0,1),(0,2),(1,2),(2,3),(4,5)]
    for n in range(7):
        counts=[sum(a in subset and b in subset for a,b in edges) for subset in combinations(range(6),n)]
        mean,var,_,_=moments(6,edges,n)
        if mean!=Fraction(sum(counts),len(counts)) or var!=sum((x-mean)**2 for x in counts)/len(counts):
            raise ArithmeticError('indicator formula and exact enumeration disagree')


def run(graph, positives, roster, dest):
    check_small_graph()
    with np.load(graph) as z:source=z['id']
    with gzip.open(positives,'rt') as f:
        edges=[(int(r['archive_i']),int(r['archive_j'])) for r in csv.DictReader(f)]
    if len(set(edges))!=len(edges) or any(a>=b for a,b in edges):
        raise ValueError('graph contains duplicate or reversed edges')
    N=len(source)
    sample=set(map(int,roster.read_text().splitlines()))
    if not sample.issubset(set(source)):
        raise ValueError('unknown model in frozen roster')
    observed=sum(a in sample and b in sample for a,b in edges)
    sizes=[100,250,500,1000,2000,4000,8000,N]
    with dest.open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('archive_models graph_edges adjacent_edge_pairs disjoint_edge_pairs sample_models mean_num mean_den variance_num variance_den mean sd frozen_observed'.split())
        for n in sizes:
            mean,var,adjacent,disjoint=moments(N,edges,n)
            out.writerow((N,len(edges),adjacent,disjoint,n,mean.numerator,mean.denominator,var.numerator,var.denominator,
                          float(mean),sqrt(var),observed if n==len(sample) else ''))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('graph','positives','roster','output'):p.add_argument(k,type=Path)
    args=p.parse_args()
    run(args.graph,args.positives,args.roster,args.output)
