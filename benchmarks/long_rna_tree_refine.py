"""Tighten intervals only on the 133 edges that can occur in the 0.8 RNA cut."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.distance import squareform

from benchmarks.certificate_audit import scale_interval
from benchmarks.long_rna_closure_stationary import kernel
from benchmarks.long_rna_cluster_cuts import ticks
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import fit, sites, rna_scale


def main(cache,library,out):
    with gzip.open('results/long-rna-pools/certificates.csv.gz','rt') as f:
        edges = [r for r in csv.DictReader(f) if r['kind']=='lower']
    assert len(edges)==133
    check = kernel(library)
    with (out/'edge-refinement.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target i j largest_failed_trial smallest_excluded_score_per_10000 distance_lower_ticks tests'.split())
        for t in sorted({r['target'] for r in edges}):
            with np.load(cache/f'{t}.npz') as src, np.load(out/f'{t}.npz') as z:
                xyz,grid=src['xyz'],src['grid']
                five=squareform(z['five'])
            L=xyz.shape[1]
            dlo,dhi=scale_interval(L)
            for row in edges:
                if row['target'] != t:
                    continue
                i,j=int(row['i']),int(row['j'])
                a,b=grid[i],grid[j]
                weights=np.ones((1,L,1))
                for _ in range(10):
                    pos=fit(xyz[i:i+1],xyz[j:j+1],weights)
                    weights=sites(pos,xyz[j:j+1],rna_scale(L))[:,:,None]**2
                weights=np.rint(1024*weights.ravel()).astype(np.int64)
                floor=weighted_floor(a,b,weights)
                # Fits guide which thresholds to try. Only a successful global
                # exclusion supplies a lower bound on the true distance.
                left=max(8000,int((1-five[i,j]**2)*10000)-1)
                right=10000
                tests=0
                failed=''
                while right-left>4:
                    trial=(right+left)//2
                    q=Fraction(trial,10000)
                    stats=np.zeros(4,np.int64)
                    result=check(a,b,np.zeros_like(a),L,dlo,dhi,512,8,stats,q.numerator,q.denominator,weights,floor)
                    if result not in (0,1) or stats[2]:
                        raise ArithmeticError('invalid cover')
                    tests+=1
                    if result:
                        right=trial
                    else:
                        left=trial
                        failed=trial
                w.writerow([t,i,j,failed,right,ticks(Fraction(right,10000),False),tests]);f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','library','out'):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
