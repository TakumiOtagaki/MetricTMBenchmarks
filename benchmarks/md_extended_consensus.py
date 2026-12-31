"""Place every member of the unique maximal group extending the R2454 quartet."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.fractional_source_grids import archived_decimals
from benchmarks.md_common_quartet import placement
from benchmarks.md_verify_quartet import place,score


def run(archive,folder):
    with (folder/'full_pool_anchored_groups.csv').open() as f:
        groups=list(csv.DictReader(f))
    if len(groups)!=2 or groups[0]['archive_ids']!=groups[1]['archive_ids']:
        raise ValueError('Expected a unique largest extension')
    names=groups[0]['archive_ids'].split()
    source=dict(archived_decimals('R2454',archive,set(names)))
    if set(source)!=set(names):
        raise ValueError('Missing archive models')
    best=(-1,None,None,None,None)
    for order in (names[k:]+names[:k] for k in range(len(names))):
        coords=np.stack([np.array(source[k],dtype=float) for k in order])
        _,rot,trans,baseline,obtained=placement(coords)
        minimum=float(obtained.min())
        if minimum>best[0]:
            best=minimum,order,rot,trans,baseline
    _,order,rot,trans,baseline=best
    exact={}
    with (folder/'extended_poses.csv').open('w') as f:
        keys=['archive_id','qx','qy','qz','qw','tx','ty','tz','translation_den']
        w=csv.DictWriter(f,keys,lineterminator='\n')
        w.writeheader()
        for k,name in enumerate(order):
            q=np.rint(Rotation.from_matrix(rot[k]).as_quat()*10**12).astype(np.int64)
            t=np.rint(trans[k]*10**6).astype(np.int64)
            row=dict(zip(keys,[name,*map(int,q),*map(int,t),10**6]))
            exact[name]=place(row,source[name])
            w.writerow(row)
    centroid=sum(exact.values())/len(exact)
    lower=[]
    precision=10**12
    with (folder/'extended_scores.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('model1','model2','exact_score_floor','denominator'))
        for a,b in combinations(sorted(names,key=int),2):
            s=score(exact[a],exact[b])
            lower.append(s)
            w.writerow((a,b,s.numerator*precision//s.denominator,precision))
        for a in sorted(names,key=int):
            s=score(exact[a],centroid)
            w.writerow((a,'mean',s.numerator*precision//s.denominator,precision))
    dispersion=np.stack([np.linalg.norm(np.array(exact[name]-centroid,dtype=float),axis=1) for name in names])
    with (folder/'extended_dispersion.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('residue','maximum_to_mean_A','rms_to_mean_A'))
        for k in range(dispersion.shape[1]):
            w.writerow((k+1,max(dispersion[:,k]),np.sqrt(np.mean(dispersion[:,k]**2))))
    print('Extended group, exact common-frame bottleneck, starting Kabsch bottleneck:',
          names,float(min(lower)),float(baseline.min()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    run(a.archive,a.folder)
