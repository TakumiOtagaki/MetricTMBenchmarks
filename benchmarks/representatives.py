"""Select a deterministic covering subset using only accepted edges at tau=0.8."""
import csv
import gzip
from collections import defaultdict

from benchmarks.test_split import OUT


def cover(neighbors):
    remaining = set(neighbors)
    assignments = {}
    while remaining:
        # Deterministic tie break: smallest local model index.
        chosen = max(sorted(remaining),key=lambda i:len(remaining & neighbors[i]))
        covered = (remaining & neighbors[chosen]) | {chosen}
        assignments.update(dict.fromkeys(covered,chosen))
        remaining -= covered
    return assignments


def main():
    groups = defaultdict(dict)
    with gzip.open(OUT/'pairs.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['scale']!='rna':
                continue
            i,j = int(r['i']),int(r['j'])
            neighbors = groups[r['target']]
            for k in (i,j):
                neighbors.setdefault(k,set())
            if max(float(r['common']),float(r['refined']))>=.8:
                neighbors[i].add(j)
                neighbors[j].add(i)
    with (OUT/'representatives.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['target','model','representative'])
        for t,neighbors in sorted(groups.items()):
            for model,rep in sorted(cover(neighbors).items()):
                assert model==rep or rep in neighbors[model]
                w.writerow([t,model,rep])

if __name__=='__main__':
    main()
