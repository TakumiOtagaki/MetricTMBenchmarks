"""Time complete target batches including original CIF parsing, screening and fitting."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.fractional_matching import EdgeSet, full_edges, sparse_edges, penalties_for, upper_bound
from benchmarks.fractional_pilot import DEST, groups
from benchmarks.test_split import SEED, index, sites, matching, fit, refinement, rna_scale

RULES = ('original','sparse_fractional','dense_fractional')


def classify(coords, seed, rule):
    n,length,_ = coords.shape
    d = rna_scale(length)
    i,j = np.triu_indices(n,1)
    poses, lengths = index(coords,seed)
    initial = sites(poses[i],poses[j],d).mean(axis=1)
    state = (initial>=.8).astype(np.int8)
    ids = np.flatnonzero(state==0)
    old = matching(lengths,i[ids],j[ids],d,length)
    state[ids[old<.8]] = -1
    ids = np.flatnonzero(state==0)
    if rule != 'original' and len(ids):
        edges = sparse_edges(length,n,seed) if rule=='sparse_fractional' else full_edges(length)
        g = EdgeSet(length,edges)
        features = g.features(coords)
        for pos in ids:
            w = penalties_for(features[i[pos]],features[j[pos]],d)
            if upper_bound(length,g.fractional(w),w)<.8:
                state[pos] = -1
    ids = np.flatnonzero(state==0)
    if len(ids):
        x,y = coords[i[ids]],coords[j[ids]]
        vals = sites(fit(x,y,np.ones((1,length,1))),y,d)
        lower = vals.mean(axis=1)
        active = lower < .8
        if active.any():
            lower[active] = refinement(x[active],y[active],d,vals[active])
        state[ids[lower>=.8]] = 1
    return state,len(ids)


def run(cache,fasta,dest,repeats):
    expected = defaultdict(dict)
    with gzip.open(dest/'bounds.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            expected[r['target']][int(r['i']),int(r['j'])] = r
    with (dest/'timing.csv').open('w') as f:
        wr = csv.writer(f)
        wr.writerow('target rule repeat parse_s classify_s total_s kabsch_pairs accepted rejected unresolved'.split())
        for k,(target,models) in enumerate(sorted(groups().items())):
            for rep in range(repeats):
                for shift in range(len(RULES)):
                    rule = RULES[(k+rep+shift)%len(RULES)]
                    start = perf_counter()
                    seq = ''.join(s.strip() for s in (fasta/(target+'.fasta')).read_text().splitlines() if not s.startswith('>'))
                    coords = np.stack([read_trace((cache/(r['sha256']+'.cif')).read_bytes(),seq)[2] for r in models])
                    middle = perf_counter()
                    state,kabsch = classify(coords,SEED+int(target,36),rule)
                    end = perf_counter()
                    truth = []
                    for p in zip(*np.triu_indices(len(coords),1)):
                        r = expected[target].get(p)
                        truth.append(-1 if r is None else 1 if float(r['lower'])>=.8 else
                                     -1 if rule!='original' and float(r[rule])<.8 else 0)
                    np.testing.assert_array_equal(state,truth)
                    wr.writerow([target,rule,rep,middle-start,end-middle,end-start,kabsch,
                                 sum(state==1),sum(state==-1),sum(state==0)])
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('fasta',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    run(args.cache,args.fasta,args.output,args.repeats)
