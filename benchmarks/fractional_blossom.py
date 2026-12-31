"""Measure the integral optimum on one uniformly drawn original-open pair per target."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np

from benchmarks.fractional_matching import EdgeSet, full_edges, penalties_for, sparse_edges
from benchmarks.fractional_pilot import DEST, groups
from benchmarks.test_split import SEED, rna_scale

SAMPLE_SEED = 751098


def run(cache,dest):
    rows=defaultdict(list)
    with gzip.open(dest/'bounds.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if float(r['lower'])<.8:
                rows[r['target']].append(r)
    with (dest/'integral_control.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target i j scope greedy_upper optimal_integral_upper fractional_upper integral_edges'.split())
        for target,models in sorted(groups().items()):
            if not rows[target]:
                continue
            rng=np.random.default_rng(SAMPLE_SEED+int(target,36))
            r=rows[target][rng.integers(len(rows[target]))]
            i,j=int(r['i']),int(r['j'])
            a,b=[np.load(cache/(models[h]['sha256']+'.npy')) for h in (i,j)]
            L=len(a)
            for kind,edges in [('sparse',sparse_edges(L,len(models),SEED+int(target,36))),('dense',full_edges(L))]:
                graph=EdgeSet(L,edges)
                w=penalties_for(graph.features(a),graph.features(b),rna_scale(L))
                g=nx.Graph()
                # Re-express each binary64 weight as an exact integer over the common
                # power-of-two denominator, so Blossom comparisons are exact.
                rationals=[float(t).as_integer_ratio() for t in w]
                den=max(v for u,v in rationals)
                g.add_weighted_edges_from((int(x),int(y),u*(den//v)) for (x,y),(u,v) in zip(edges,rationals))
                matching=sorted(tuple(sorted(e)) for e in nx.max_weight_matching(g))
                ui=1-sum(g[x][y]['weight'] for x,y in matching)/(den*L)
                ug,uf=float(r[kind+'_greedy']),float(r[kind+'_fractional'])
                if not uf-1e-12 <= ui <= ug+1e-12:
                    raise ValueError('ordering contradiction')
                wr.writerow([target,i,j,kind,ug,ui,uf,' '.join(f'{x}-{y}' for x,y in matching)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    args=p.parse_args()
    run(args.cache,args.output)
