"""Sensitivity to the reference pose and matching partitions on fixed test models."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from benchmarks.test_split import OUT, SEED, index, matching, rna_scale, sites


def main(cache):
    groups = defaultdict(list)
    for r in csv.DictReader((OUT/'manifest.csv').open()):
        if r['status']=='ok':
            groups[r['target']].append(r['sha256'])
    with (OUT/'seed_check.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['target','rep','seed','common_accept','pair_reject','unresolved'])
        for target, names in groups.items():
            coords = np.stack([np.load(cache/(s+'.npy')) for s in names])
            n,length,_ = coords.shape
            i,j = np.triu_indices(n,1)
            d = rna_scale(length)
            for rep in range(10):
                seed = SEED+int(target,36)+rep*1_000_003
                poses, lengths = index(coords,seed)
                accept = sites(poses[i],poses[j],d).mean(axis=1)>=.8
                reject = matching(lengths,i,j,d,length)<.8
                assert not np.any(accept & reject)
                w.writerow([target,rep,seed,accept.sum(),reject.sum(),(~(accept|reject)).sum()])

if __name__=='__main__':
    main(Path(sys.argv[1]))
