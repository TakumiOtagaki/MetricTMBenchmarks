"""Run from repository root with python -m benchmarks.pilot CACHE."""
import csv
import itertools
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import metrictm as tm

seed = 20261206
rng = np.random.default_rng(seed)
cache = Path(sys.argv[1])
d0 = 3.5  # explicit experimental scale in Angstroms, common to all runs
groups = {}
with open('results/rna_manifest.csv') as f:
    for row in csv.DictReader(f):
        if row['status'] == 'ok':
            groups.setdefault(row['target'], []).append((row['member'], np.load(cache/(row['sha256']+'.npy'))))
base = rng.normal(size=(48,3)).cumsum(axis=0)*3
synthetic = []
for i in range(24):
    x = base + rng.normal(scale=0.3, size=base.shape)
    if i%3 == 1:
        angle = rng.uniform(0.4,2.5)
        c, s = np.cos(angle), np.sin(angle)
        x[24:] = (x[24:]-x[23]) @ [[c,s,0],[-s,c,0],[0,0,1]] + x[23]
    if i%3 == 2:
        x[::4] += rng.normal(scale=8, size=x[::4].shape)
    synthetic.append((f'synthetic-{i}', x))
groups['synthetic'] = synthetic
with open('results/pairs.csv','w') as out, open('results/summary.csv','w') as summary:
    w, sw = csv.writer(out), csv.writer(summary)
    w.writerow('target i j pivot_lower pivot_upper common_frame kabsch matching_upper lower upper irls pair_ns irls_ns'.split())
    sw.writerow('target N L d0 tau accept reject unresolved median_width prep_ns'.split())
    for target, records in groups.items():
        start = clock()
        models = [r[1] for r in records]
        length = len(models[0])
        edges = np.array([rng.permutation(length)[:2*(length//2)].reshape(-1,2) for _ in range(8)])
        features = [tm.matching_features(x,edges) for x in models]
        p = int(rng.integers(len(models)))
        poses = [tm.fit(x,models[p]) for x in models]
        pivot = [np.array([[tm.score(z,models[p],d0),tm.matching_upper(a,features[p],length,d0)]])
                 for z,a in zip(poses,features)]
        prep = clock()-start
        pairs = []
        for i,j in itertools.combinations(range(len(records)),2):
            start = clock()
            x,y = models[i],models[j]
            pl,pu = tm.pivot_bounds(pivot[i],pivot[j])
            cf = tm.score(poses[i],poses[j],d0)
            pose = tm.fit(x,y)
            kb = tm.score(pose,y,d0)
            mu = tm.matching_upper(features[i],features[j],length,d0)
            lo, hi = max(pl,cf,kb), min(pu,mu)
            end = clock()
            ref = tm.refine(x,y,d0,pose)
            elapsed = clock()-end
            if lo > hi or ref > hi:
                raise ArithmeticError((target,i,j,lo,hi,ref))
            w.writerow([target,records[i][0],records[j][0],pl,pu,cf,kb,mu,lo,hi,ref,end-start,elapsed])
            pairs.append((lo, hi))
        lo,hi = np.array(pairs).T
        for tau in (.3,.5,.6,.7,.8,.9,.95):
            a,r = sum(lo>=tau),sum(hi<tau)
            sw.writerow([target,len(records),length,d0,tau,a,r,len(lo)-a-r,np.median(hi-lo),prep])
