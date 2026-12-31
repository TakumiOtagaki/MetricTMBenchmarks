"""Continue the published initial search on just its undecided RNA pairs."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from time import process_time, perf_counter

import numpy as np

from benchmarks.complete_threshold import pool, warm, load_cutoff
from benchmarks.curvature_benchmark import load_kernel
from benchmarks.stationary_cover import StationaryCover


def main(work, out):
    selected = defaultdict(list)
    with gzip.open('results/test42/pairs.csv.gz','rt') as stream:
        for r in csv.DictReader(stream):
            if r['scale'] == 'rna' and float(r['match']) >= .8 and max(float(r[k]) for k in ('common','refined')) < .8:
                selected[r['target']].append((int(r['i']),int(r['j'])))
    assert sum(map(len,selected.values())) == 4432
    opts = argparse.Namespace(exact=True,exact_timeout_ms=0,rotation_kernels=work/'kernels',rotation_nodes=1500,rotation_depth=9,
        translation_splits=1,curvature_max_sites=192,curvature_nodes=256,stationary_nodes=8000,
        stationary_depth=19,multistart=False,nodes=10000,coarse_depth=23,fine_nodes=300000,
        fine_depth=25,mode=4)
    rigid = load_cutoff(work/'rigid.so')
    curvature = load_kernel(work/'curvature.so')
    stationary = StationaryCover(work/'stationary.so')
    warm()
    out.mkdir(parents=True,exist_ok=True)
    with (work/'data/manifest.csv').open() as manifest, (out/'pairs.csv').open('x') as pairs, (out/'time.csv').open('x') as timings:
        w=csv.writer(pairs,lineterminator='\n')
        t=csv.writer(timings,lineterminator='\n')
        w.writerow(['target','i','j','decision','stage'])
        t.writerow(['target','pairs','cpu_s','elapsed_s'])
        for row in csv.DictReader(manifest):
            target=row['target']
            if not selected[target]:
                continue
            indices=tuple(np.array(selected[target],dtype=int).T.copy())
            start,clock=process_time(),perf_counter()
            with np.load(work/'data'/row['file']) as arrays:
                i,j,status,stage,*_=pool(arrays,int(row['seed']),False,rigid,opts,
                    stationary=stationary,curvature=curvature,pairs=indices)
            for a,b,s,label in zip(i,j,status,stage):
                w.writerow([target,a,b,{-1:'R',0:'U',1:'A'}[s],label])
            pairs.flush()
            t.writerow([target,len(i),process_time()-start,perf_counter()-clock])
            timings.flush()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('out',type=Path)
    main(**vars(parser.parse_args()))
