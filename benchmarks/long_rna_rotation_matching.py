"""Integer rotation-cell exclusion using permutations of long RNA sites."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from benchmarks.certificate_audit import B, scale_interval


@njit
def root(n):
    r = int(np.sqrt(n))
    while r*r > n:
        r -= 1
    while (r+1)*(r+1) <= n:
        r += 1
    return r


@njit
def node(q, dx, dy, basic, span, table, chart, level, budget):
    w,a,b,c = q
    n = w*w+a*a+b*b+c*c
    matrix = np.array([[n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                       [2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)],
                       [2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)]])
    angle = min(2*65536, root((12*65536**2)//n)+1)
    for k in range(dx.shape[0]):
        total = 0
        for i in range(dx.shape[1]):
            v = dx[k,i]
            sq = 0
            for axis in range(3):
                row = matrix[axis]
                value = (row[0]*v[0]+row[1]*v[1]+row[2]*v[2])//n - dy[k,i,axis]
                sq += value*value
            error = (angle*span[k,i]+65535)//65536+6
            gap = max(0, basic[k,i], root(sq)-error)
            total += table[min(gap//100, len(table)-1)]
        if 5*total > 2*B*dx.shape[1]:
            return True,1
    if level >= 10 or budget <= 1:
        return False,1
    visited = 1
    for bits in range(8):
        child = 2*q
        bit = 0
        for j in range(4):
            if j != chart:
                child[j] += 2*((bits>>bit)&1)-1
                bit += 1
        ok, count = node(child,dx,dy,basic,span,table,chart,level+1,budget-visited)
        visited += count
        if not ok:
            return False,visited
    return True,visited


def norm_floor(v):
    sq = (v*v).sum(axis=-1)
    r = np.sqrt(sq).astype(np.int64)
    if not np.all((r*r<=sq) & (sq<(r+1)**2)):
        raise ArithmeticError("square-root enclosure failed")
    return r


def certify(x,y,table):
    if np.max(np.abs(x))>10**7 or np.max(np.abs(y))>10**7:
        raise ValueError("grid exceeds integer arithmetic range")
    # Any permutation is valid. Select two, one without a pose and one near
    # the least-squares rotation. Floating point is used only to pick edges.
    vx = x[:,None] - x
    vy = y[:,None] - y
    lx, ly = norm_floor(vx), norm_floor(vy)
    gap = np.maximum(0, abs(lx-ly)-5)
    u,_,vt = np.linalg.svd((x-x.mean(0)).T @ (y-y.mean(0)))
    u[:,-1] *= np.sign(np.linalg.det(u@vt))
    aligned_gaps = np.linalg.norm(vx @ (u@vt) - vy, axis=-1).astype(np.int64)
    permutations = []
    for g in (gap,aligned_gaps):
        ix,jx = linear_sum_assignment(table[np.minimum(g//100,len(table)-1)], maximize=True)
        if not np.array_equal(ix,np.arange(len(x))) or len(np.unique(jx)) != len(x):
            raise ArithmeticError("invalid permutation")
        permutations.append(jx)
    iy = np.stack(permutations)
    ix = np.arange(len(x))
    args = (x-x[iy],y-y[iy],gap[ix,iy],lx[ix,iy]+1,table)
    count = 0
    for chart in range(4):
        q = np.zeros(4, np.int64)
        q[chart] = 1
        ok, used = node(q,*args,chart,0,40000-count)
        count += used
        if not ok:
            return False,count
    return True,count


def main(cache, folder, output):
    from math import isqrt
    # Integer floor of a lower bound for the two-site shortfall.
    def penalty(g, d):
        if 3*g*g <= 4*d*d:
            return B*2*g*g//(4*d*d+g*g)
        z = g*g+2*d*d+g*isqrt(g*g+4*d*d)
        return B*(z-4*d*d)//(z-2*d*d)
    with (folder/'witnesses.csv').open() as f:
        roster = [(r['target'],int(r['i']),int(r['j'])) for r in csv.DictReader(f)]
    with output.open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['target','i','j','excluded','rotation_cells','cpu_s'])
        for target in sorted({t for t,i,j in roster}):
            xyz = np.load(cache/f'{target}.npz')['grid'].astype(np.int64)
            d = scale_interval(xyz.shape[1])[1]
            table = np.array([penalty(k*100,d) for k in range(40001)])
            for t,i,j in roster:
                if t==target:
                    start = process_time()
                    excluded,visits = certify(xyz[i],xyz[j],table)
                    writer.writerow([t,i,j,int(excluded),visits,process_time()-start])
                    f.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache','folder','output'):
        parser.add_argument(name,type=Path)
    arguments = parser.parse_args()
    main(arguments.cache,arguments.folder,arguments.output)
