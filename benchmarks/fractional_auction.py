"""Threshold-only comparison of feasible partial assignments and price upper bounds."""
import argparse
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from benchmarks.fractional_cascade import graph_arrays
from benchmarks.fractional_certified import features, forward, table, weights
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_pilot import DEST
from benchmarks.fractional_quantized import GRID, UNIT, scale_upper
from benchmarks.test_split import SEED


def adjacency(length, graph):
    off, right, _ = graph
    edges = [[] for i in range(length)]
    for i in range(length):
        for j in right[off[i]:off[i+1]]:
            edges[i].append(j)
            edges[j].append(i)
    return (np.r_[0, np.cumsum([len(a) for a in edges])],
            np.array([v for a in edges for v in a], dtype=np.int64))


@njit(cache=True)
def trial(w, off, neighbors, threshold, upper_target, epsilon):
    """Return 1 for a feasible rejection, -1 for insufficient possible weight, else 0."""
    n = len(w)
    prices = np.zeros(n, dtype=np.int64)
    holders = np.full(n, -1, dtype=np.int64)
    scores = np.zeros(n, dtype=np.int64)
    primal = 0
    bids = 0
    for start in range(n):
        row = start
        while row >= 0:
            # Leaving this row unmatched is an unlimited zero-value option.
            highest = runner = 0
            chosen = -1
            for k in range(off[row], off[row+1]):
                col = neighbors[k]
                net = w[row, col] - prices[col]
                if net > highest:
                    highest, runner, chosen = net, highest, col
                elif net > runner:
                    runner = net
            if chosen < 0:
                break
            old = holders[chosen]
            primal += w[row, chosen] - scores[chosen]
            scores[chosen] = w[row, chosen]
            holders[chosen] = row
            prices[chosen] += highest - runner + epsilon
            if primal > threshold:
                return 1
            row = old
            bids += 1
            if bids >= 12*n:
                break
        if bids >= 12*n:
            break
    # The dual is feasible even following the bid cap or a suboptimal primal.
    upper = prices.sum()
    for row in range(n):
        best = 0
        for k in range(off[row], off[row+1]):
            col = neighbors[k]
            best = max(best, w[row,col]-prices[col])
        upper += best
        if upper > upper_target:
            return 0
    return -1


def run(tag, grids, dest):
    with np.load(grids/(tag+'.npz')) as archive:
        grid=archive['coarse']
    length=grid.shape[1]
    with gzip.open(dest/(tag+'_bounds.csv.gz'),'rt') as f:
        rows=[r for r in csv.DictReader(f) if r['original_state']=='0']
    i=np.array([int(r['i']) for r in rows])
    j=np.array([int(r['j']) for r in rows])
    graphs=graph_arrays(length,len(grid),SEED)
    feat=features(grid,full_edges(length))
    lut=table(int(feat.max()),scale_upper(length,tag=='T1284',GRID),8)
    for graph in graphs:
        keep=~forward(feat,i,j,*graph,lut,8)
        i,j=i[keep],j[keep]
    outputs=[]
    for graph_name,graph in zip(('sparse','dense'),graphs[1:]):
        off,neighbors=adjacency(length,graph)
        ws=[weights(feat,a,b,*graph,lut,8) for a,b in zip(i,j)]
        cutoff=2*length*UNIT//5
        expected=[]
        trial(ws[0],off,neighbors,cutoff,cutoff,UNIT//64)
        for epsilon in (0,UNIT//64,UNIT//256):
            for rep in range(3):
                vals=[]
                lower=upper=0
                tick=perf_counter()
                for w in ws:
                    action=trial(w,off,neighbors,cutoff,cutoff,epsilon) if epsilon else 0
                    if action==0:
                        r,c=linear_sum_assignment(w,maximize=True)
                        hit=int(w[r,c].sum())>cutoff
                    else:
                        lower+=action==1
                        upper+=action==-1
                        hit=action==1
                    vals.append(hit)
                sec=perf_counter()-tick
                if expected:
                    assert vals==expected
                else:
                    expected=vals
                outputs.append([tag,graph_name,len(ws),sum(vals),epsilon,rep,lower,upper,len(ws)-lower-upper,sec])
        sel=~np.array(expected)
        i,j=i[sel],j[sel]
    return outputs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('grids',type=Path)
    p.add_argument('--dest',type=Path,default=DEST)
    a=p.parse_args()
    with (a.dest/'auction_sample.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target graph n reject epsilon repeat feasible_reject dual_skip full_assignment assignment_s'.split())
        for tag in ('R2454','T1284'):
            wr.writerows(run(tag,a.grids,a.dest))
            f.flush()
