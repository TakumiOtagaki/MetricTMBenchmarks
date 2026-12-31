"""Numerical screening costs on certified order reversals, excluding coordinate I/O."""
import csv
import sys
import tarfile
from fractions import Fraction
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform

from benchmarks.native_order import HERE, rows
from benchmarks.native_polish import read, polish
from benchmarks.test_split import fit, rna_scale
from metrictm import two_point_penalty


def assignment(a,b,d):
    w = squareform(two_point_penalty(abs(pdist(a)-pdist(b))/d))
    i,j = linear_sum_assignment(w,maximize=True)
    return 1-w[i,j].sum()/(2*len(a))


def timed(fn):
    value = fn()
    times = []
    for _ in range(21):
        t = perf_counter()
        fn()
        times.append(perf_counter()-t)
    return value,median(times)


def run(root):
    pairs = [r for r in rows(HERE/'candidates.csv') if r['status']=='reversed']
    extra = {r['model']:r for r in rows(HERE/'extra.csv')}
    times = {}
    for r in rows(HERE/'solver_seconds.csv'):
        times.setdefault(r['model'],[]).append(float(r['seconds']))
    assert set(times)=={extra[r['y']]['representative'] for r in pairs}
    with (HERE/'timing.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('target x y representative cutoff upper_yp upper_via_x '
                    'upper_yp_ms via_x_ms kabsch_both_ms ordinary_missed solver_s').split())
        for target in sorted({r['target'] for r in pairs}):
            ref=read((root/'Targets_RNA'/(target+'.pdb')).read_bytes())
            ids=sorted(ref)
            def coords(data):
                assert all(ref[i][0]==data[i][0] for i in ids)
                return np.asarray([data[i][1] for i in ids])
            p=coords(ref)
            d=rna_scale(len(p))
            batch=[r for r in pairs if r['target']==target]
            names={r[k] for r in batch for k in ('x','y')}
            models={}
            with tarfile.open(root/'submissions'/(target+'.tar.gz')) as archive:
                for member in archive:
                    name=Path(member.name).name
                    if name in names:
                        models[name]=coords(read(archive.extractfile(member).read()))
            def score(z):
                pose=fit(z[None],p[None],np.ones((1,len(p),1)))
                return polish(z[None],p[None],pose,d)[1]
            for r in batch:
                x,y=models[r['x']],models[r['y']]
                rep=extra[r['y']]['representative']
                lo=float(Fraction(r['lower_x']))
                cutoff=float(Fraction(r['cutoff']))
                assert lo>=cutoff
                up,tu=timed(lambda: assignment(y,p,d))
                via,tv=timed(lambda: 1-max(0,np.sqrt(1-assignment(y,x,d))-np.sqrt(1-lo))**2)
                (sx,sy),tk=timed(lambda: (score(x),score(y)))
                w.writerow([target,r['x'],r['y'],rep,cutoff,up,via,tu*1000,tv*1000,
                            tk*1000,int(sx<=sy+1e-8),median(times[rep])])


if __name__=='__main__':
    run(Path(sys.argv[1]))
