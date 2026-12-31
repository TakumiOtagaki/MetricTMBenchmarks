"""Independent integer screening and final graph accounting for the GCAA archive."""
import argparse
import csv
import gzip
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from benchmarks.fractional_boundary_replay import exact_bound
from benchmarks.fractional_matching import EdgeSet, full_edges, penalties_for
from benchmarks.test_split import SEED


@njit(cache=True)
def independent_row(features, table, i, buffer):
    n_open = 0
    for j in range(i):
        reject = False
        for m in range(8):
            accumulated = 0
            for k in range(4):
                diff = abs(features[i,m,k]-features[j,m,k])
                accumulated += table[max(0, diff-1)]
            # sum w_lower > 8/5 in units of 2^-30
            if 5*accumulated > 8*(1<<30):
                reject = True
                break
        if not reject:
            buffer[n_open] = j
            n_open += 1
    return n_open


def alternate_int_roster(coords, graph):
    # Independent source conversion via exact IEEE ratios. A common denominator
    # can be chosen as the largest power-of-two denominator seen in the trace.
    dyadic = max(float(z).as_integer_ratio()[1] for z in coords.flat)
    xyz = np.rint(coords*dyadic).astype(np.int64)
    np.testing.assert_array_equal(xyz.astype(float)/dyadic, coords)
    lengths = np.empty((len(coords), 28), dtype=np.int64)
    for k, (a, b) in enumerate(graph.edges):
        v = xyz[:,a].astype(object)-xyz[:,b].astype(object)
        sq = (v*v).sum(axis=1)
        lengths[:,k] = [isqrt(s*1024**2)//dyadic for s in sq]
    rng = np.random.default_rng(SEED)
    matchings = np.stack([rng.permutation(8).reshape(4,2) for _ in range(8)])
    features = np.ascontiguousarray(lengths[:, graph.lookup[matchings[:,:,0],matchings[:,:,1]]])
    table = []
    unit = 1<<30
    for k in range(int(features.max())+1):
        a, b = 10*k, 3*1024
        if 3*a*a <= 4*b*b:
            num, den = 2*a*a, 4*b*b+a*a
        else:
            # Rationalized form. Rounding sqrt DOWN makes p too large,
            # so (1-2p)/(1-p) is a lower bound on the penalty.
            pn = 2*b*b
            pd = a*a+2*b*b+a*isqrt(a*a+4*b*b)
            num, den = pd-2*pn, pd-pn
        table.append(unit*num//den)
    lookup = np.array(table, dtype=np.int64)
    if np.any(lookup < 0) or np.any(lookup > unit):
        raise ArithmeticError('Invalid lower-penalty table')
    buf = np.empty(len(coords), dtype=np.int64)
    first, second = [], []
    for i in range(len(coords)):
        count = independent_row(features, lookup, i, buf)
        first.extend(buf[:count])
        second.extend([i]*count)
    return np.array(first), np.array(second)


def verify_pose(row, coords):
    # Direct rational quaternion action using v + 2*(w*(u×v)+u×(u×v))/norm.
    # Row-vector motion uses the inverse sign on the one-cross term.
    u = np.array([int(row[k]) for k in ('qx','qy','qz')], dtype=object)
    w = int(row['qw'])
    norm = sum(t*t for t in u)+w*w
    tr = [Fraction(int(row[k]), int(row['translation_den'])) for k in ('tx','ty','tz')]
    x, y = coords[[int(row['frame1']),int(row['frame2'])]]
    val = Fraction(0)
    for a, b in zip(x,y):
        v = np.array([Fraction(float(z)) for z in a],dtype=object)
        cross = np.cross(u,v)
        v = v + 2*(np.cross(u,cross)-w*cross)/norm
        sq = sum((v[k]+tr[k]-Fraction(float(b[k])))**2 for k in range(3))
        val += Fraction(9,100)/(Fraction(9,100)+sq)
    val /= 8
    recorded = Fraction(int(row['score_num']),int(row['score_den']))
    if not val >= recorded >= Fraction(row['tau']):
        raise ArithmeticError('Published rigid motion does not certify the cutoff')


def audit(source, roster, folder, output):
    with np.load(source) as z:
        coords = z['coords'].astype(float)
    graph = EdgeSet(8,full_edges(8))
    tick = perf_counter()
    a,b = alternate_int_roster(coords,graph)
    alternate_time = perf_counter()-tick
    decimals = [[[Decimal.from_float(float(x)) for x in point] for point in model] for model in coords]
    feature = graph.features(coords)
    remaining = set()
    high95 = 0
    tick = perf_counter()
    with localcontext() as ctx:
        ctx.prec = 200
        for start in range(0,len(a),512):
            weights = penalties_for(feature[a[start:start+512]],feature[b[start:start+512]],.3)
            for k,w in enumerate(weights,start):
                cert = graph.fractional(w)
                terms = {tuple(graph.edges[e]):int(c) for e,c in zip(cert.ids,cert.twice)}
                num, den = exact_bound((decimals[a[k]],decimals[b[k]]),terms,False)
                if 5*num >= 4*den:
                    remaining.add((int(a[k]),int(b[k])))
                if 20*num >= 19*den:
                    high95 += 1
    decimal_time = perf_counter()-tick
    with np.load(roster) as z:
        mask = z['fractional_open']
        initial = set(zip(z['first'][mask].tolist(),z['second'][mask].tolist()))
    if remaining != initial or high95:
        raise ArithmeticError('Independent full-archive integer replay disagrees')
    with (folder/'verified_positives.csv').open() as f:
        accepted = list(csv.DictReader(f))
    positives = {(int(r['frame1']),int(r['frame2'])) for r in accepted}
    for row in accepted:
        verify_pose(row,coords)
    with gzip.open(folder/'remaining_before_cover.csv.gz','rt') as f:
        pending = {(int(r['frame1']),int(r['frame2'])) for r in csv.DictReader(f)}
    if len(accepted) != len(positives) or pending & positives or not pending|positives <= remaining:
        raise ArithmeticError('Invalid partition after the subset and pose stages')
    count = []
    for filename in ['rigid2000.csv','rigid20000.csv','rigid200000.csv','rigid1000000.csv']:
        with (folder/filename).open() as f:
            rows = list(csv.DictReader(f))
        pairs = [(int(r['frame1']),int(r['frame2'])) for r in rows]
        if len(rows) != len(pending) or set(pairs) != pending:
            raise ArithmeticError(f'Cover roster differs at {filename}')
        rejected = {p for p,r in zip(pairs,rows) if int(r['rejected'])==1}
        if any(int(r['rejected']) not in (0,1) for r in rows):
            raise ArithmeticError('Unknown cover result')
        pending -= rejected
        count.append(len(rejected))
    with output.open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(('archive_pairs','alternate_coarse_open','decimal_fractional_open',
                         'fractional_open_095','exact_poses_checked','cover_rejections','open_final',
                         'independent_scan_s','decimal_replay_s'))
        writer.writerow((len(coords)*(len(coords)-1)//2,len(a),len(remaining),high95,len(accepted),
                         sum(count),len(pending),alternate_time,decimal_time))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('source','roster','folder','output'):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    audit(args.source,args.roster,args.folder,args.output)
