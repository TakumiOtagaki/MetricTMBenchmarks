"""Try to exclude each of the 982 independently witnessed decoy positives."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from benchmarks.rotation_pool import screen


def run(a):
    hits={}
    with gzip.open(a.labels,'rt') as file:
        for row in csv.DictReader(file):
            if row['decision']=='A':
                hits.setdefault(row['target'],set()).add((int(row['i']),int(row['j'])))
    with (a.data/'manifest.csv').open() as manifest,a.out.open('x') as output:
        w=csv.writer(output,lineterminator='\n')
        w.writerow(['target','sites','source_positives','tested','wrongly_excluded','rotation_cells'])
        for r in csv.DictReader(manifest):
            target=r['target']
            with np.load(a.data/r['file']) as arrays:
                grid=arrays['coarse']
            ii,jj=np.triu_indices(len(grid),1)
            positive=hits.get(target,set())
            states=np.asarray([0 if (i,j) in positive else -1 for i,j in zip(ii,jj)])
            dropped,n,visits=screen(grid,ii,jj,states,r['molecule']=='protein',a.kernels,1500,9,1)
            if dropped or len(positive)!=n:
                raise ValueError(('positive control failed',target,len(positive),n,dropped))
            w.writerow([target,grid.shape[1],len(positive),n,len(dropped),visits]);output.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','labels','kernels','out'):
        p.add_argument(key,type=Path)
    run(p.parse_args())
