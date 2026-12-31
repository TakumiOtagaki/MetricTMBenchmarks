"""Compare upper bounds on every unresolved pair and every known positive in test42."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.fractional_matching import EdgeSet, full_edges, sparse_edges, penalties_for, upper_bound
from benchmarks.test_split import SEED, OUT

DEST = Path('results/extended_study/fractional')
METHODS = ['sparse_greedy','sparse_fractional','dense_greedy','dense_fractional']


def groups():
    records = defaultdict(list)
    with (OUT/'manifest.csv').open() as source:
        for row in csv.DictReader(source):
            if row['status'] == 'ok':
                records[row['target']].append(row)
    return records


def run(cache, dest):
    dest.mkdir(parents=True, exist_ok=True)
    pairs = defaultdict(list)
    with gzip.open(OUT/'pairs.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            if r['scale'] == 'rna' and float(r['match']) >= .8:
                pairs[r['target']].append(r)
    with gzip.open(dest/'bounds.csv.gz', 'wt') as bf, gzip.open(dest/'witnesses.csv.gz','wt') as wf:
        bounds, witnesses = csv.writer(bf), csv.writer(wf)
        bounds.writerow(['target','i','j','lower','original_upper']+METHODS)
        witnesses.writerow(['target','i','j','method','upper','residue_i-residue_j-numerator'])
        summary = []
        for target, models in sorted(groups().items()):
            controls = 0
            additional = np.zeros(len(METHODS), dtype=int)
            coords = np.stack([np.load(cache/(r['sha256']+'.npy')) for r in models])
            n,length,_ = coords.shape
            graphs = [EdgeSet(length,sparse_edges(length,n,SEED+int(target,36))),EdgeSet(length,full_edges(length))]
            features = [g.features(coords) for g in graphs]
            for r in pairs[target]:
                i,j = int(r['i']), int(r['j'])
                lower = max(float(r['common']),float(r['refined']))
                upper = []
                for k,(graph,feat) in enumerate(zip(graphs,features)):
                    penalties = penalties_for(feat[i],feat[j],float(r['d']))
                    for h, cert in enumerate([graph.greedy(penalties),graph.fractional(penalties)]):
                        value = upper_bound(length,cert,penalties)
                        if value+1e-12 < lower:
                            raise ValueError(f'contradiction in {target} {i} {j}')
                        upper.append(value)
                        if value < .8:
                            edges = graph.edges[cert.ids]
                            terms = ' '.join(f'{a}-{b}-{c}' for (a,b),c in zip(edges,cert.twice))
                            witnesses.writerow([target,i,j,METHODS[2*k+h],value,terms])
                if upper[1] > float(r['match']) + 1e-12 or upper[3] > min(upper)+1e-12:
                    raise ValueError(f'violated graph inclusion in {target}')
                bounds.writerow([target,i,j,lower,r['match']]+upper)
                controls += int(lower >= .8)
                additional += np.asarray(upper) < .8
            summary.append([target, len(pairs[target])-controls, controls, *additional])
    with (dest/'by_target.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['target','original_open','positive_controls']+METHODS)
        writer.writerows(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--output',type=Path,default=DEST)
    args = parser.parse_args()
    run(args.cache,args.output)
