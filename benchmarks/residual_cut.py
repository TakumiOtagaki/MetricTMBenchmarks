"""Integer flow lower bounds on unavoidable TM-score shortfall.

The separation graph uses only conservative distances on decimal input grids.
Each unit of integral flow witnesses that much unavoidable loss, counted twice
for the two copies of each residue. See reports/followup/residual_cut.md.
"""
import argparse
import csv
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from benchmarks.certificate_audit import scale_interval
from benchmarks.fractional_pilot import groups

J = 32
LEVELS = np.array([1,2,3,4,6,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,128,160,192,256])
UNITS = 100000


def distance_floors(points):
    """Euclidean distances in 1/10000 Å grid units, rounded down exactly."""
    delta = points[:,None,:]-points[None,:,:]
    if np.abs(delta).max()>10**9:
        raise ValueError('outside int64 squared-distance range')
    squared = np.einsum('ijk,ijk->ij',delta,delta)
    return np.fromiter((isqrt(int(v)) for v in squared.flat),np.int64,count=squared.size).reshape(squared.shape)


def capacity_graph(gaps, scale_hi, levels=LEVELS, unit=J):
    """Construct a directed graph with integer capacities safely below 2**31."""
    L = len(gaps)
    K = len(levels)
    costs = UNITS*levels**2//(unit**2+levels**2)
    weights = np.diff(costs,prepend=0)
    right = L*K
    source,sink = 2*right,2*right+1
    inf = 2*L*int(costs[-1])+1
    if inf >= 2**31:
        raise ValueError('graph exceeds supported capacity range')
    left_nodes = np.arange(right).reshape(L,K)
    flat = left_nodes.ravel()
    rows = [np.full(right,source),flat+right,left_nodes[:,:-1].ravel(),(left_nodes[:,1:]+right).ravel()]
    cols = [flat,np.full(right,sink),left_nodes[:,1:].ravel(),(left_nodes[:,:-1]+right).ravel()]
    caps = [np.tile(weights,L),np.tile(weights,L),np.full(L*(K-1),inf),np.full(L*(K-1),inf)]
    # A cut can leave both threshold events unpaid only if a+b exceeds the gap.
    # The chain arcs imply every smaller threshold from the maximal frontier.
    for k,a in enumerate(levels):
        partner = np.searchsorted(levels*scale_hi,unit*gaps-a*scale_hi,side='right')-1
        keep = partner>=0
        if k+1<K:
            # If both thresholds still fit at k+1, only the latter arc is needed.
            keep &= (unit*gaps < (levels[k+1]+levels[np.maximum(0,partner)])*scale_hi)
        i,j = np.nonzero(keep)
        rows.append(i*K+k)
        cols.append(right+j*K+partner[i,j])
        caps.append(np.full(len(i),inf))
    return coo_matrix((np.concatenate(caps),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(sink+1,sink+1),dtype=np.int64).tocsr(),source,sink


def bound(gaps,dhi,levels=LEVELS,unit=J):
    graph,source,sink=capacity_graph(gaps,dhi,levels,unit)
    flow = maximum_flow(graph,source,sink)
    # Check the integer witness independently of its reported optimality.
    signed = flow.flow
    if (signed + signed.T).nnz or (signed>graph).nnz:
        raise ArithmeticError('invalid signed edge capacities')
    balance=np.asarray(signed.sum(axis=1)).ravel()
    value=int(balance[source])
    if value!=flow.flow_value or balance[sink]!=-value or np.any(balance[:source]):
        raise ArithmeticError('invalid flow conservation')
    return value, 2*len(gaps)*UNITS, graph.nnz


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--coarse',action='store_true')
    args=p.parse_args()
    manifest=groups()
    with open('results/extended_study/remaining_poses.csv') as source, args.output.open('x') as dest:
        writer=csv.writer(dest,lineterminator='\n')
        writer.writerow('target i j fractional_upper flow_shortfall_num denominator arcs seconds'.split())
        target=None
        for row in csv.DictReader(source):
            if target != row['target']:
                target=row['target']
                lengths=[distance_floors(np.load(args.cache/(m['sha256']+'.grid.npy'))) for m in manifest[target]]
                dest.flush()
            i,j=int(row['i']),int(row['j'])
            start=perf_counter()
            gaps=np.maximum(0,np.abs(lengths[i]-lengths[j])-5)
            num,den,arcs=bound(gaps,scale_interval(len(gaps))[1],LEVELS[1::2] if args.coarse else LEVELS)
            writer.writerow([target,i,j,row['fractional_upper'],num,den,arcs,perf_counter()-start])


if __name__=='__main__':
    main()
