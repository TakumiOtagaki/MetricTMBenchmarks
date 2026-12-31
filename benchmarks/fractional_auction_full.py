"""Time the threshold-only auction cascade on complete certified model pools."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from benchmarks.fractional_auction import adjacency, trial
from benchmarks.fractional_cascade import graph_arrays
from benchmarks.fractional_certified import classify, warm
from benchmarks.fractional_inline import PoseChecks, shared_hits, separate_hits
from benchmarks.fractional_pilot import DEST,groups
from benchmarks.test_split import SEED


def run(source,grids,out,dest,repeats):
    warm()
    pts=np.zeros((2,4,3),dtype=np.int64)
    ids=np.zeros(1,dtype=np.int64)
    shared_hits(pts,ids,ids,3000)
    separate_hits(pts,ids,ids,np.array([[0,0,0,32768]]),np.zeros((1,3),dtype=np.int64),3000)
    trial(np.ones((4,4),dtype=np.int32),*adjacency(4,graph_arrays(4,2,SEED)[2]),4,4,1)
    manifest=groups() if source.is_dir() else {}
    tag='test42' if manifest else source.stem
    original=np.load(dest/(tag+'_certified_labels.npz'))
    bands={}
    saved={}
    for idx,target in enumerate(sorted(manifest) if manifest else (tag,)):
        if manifest:
            x=np.stack([np.load(source/(r['sha256']+'.npy')) for r in manifest[target]])
        else:
            with np.load(source) as z:
                full=z['coords']
            x=full[np.sort(np.random.default_rng(SEED).permutation(len(full))[:1000])]
        with np.load(grids/(target+'.npz')) as z:
            q,fine=z['coarse'],z['fine']
        for rep in range(repeats):
            for policy in (('cascade','auction') if (idx+rep)%2==0 else ('auction','cascade')):
                near=np.zeros(len(x)*(len(x)-1)//2,dtype=bool)
                state,stats=classify(x,q,SEED+int(target,36) if manifest else SEED,
                                     tag=='T1284',policy,8,PoseChecks(fine),near)
                np.testing.assert_array_equal(state,original[target])
                band=near & (state==0)
                if target in bands:
                    np.testing.assert_array_equal(band,bands[target])
                else:
                    bands[target]=band
                saved[target]=state
                counts=[np.count_nonzero(state==v) for v in (1,-1,0)]
                out.writerow([tag,target,rep,policy,stats[0],stats[1],*counts,band.sum(),
                              hashlib.sha256(state.tobytes()).hexdigest()])
                yield
    np.savez_compressed(dest/(tag+'_auction_labels.npz'),**saved)
    np.savez_compressed(dest/(tag+'_auction_band.npz'),**bands)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('grids',type=Path)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--dest',type=Path,default=DEST)
    a=p.parse_args()
    with (a.dest/'auction_full.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('ensemble target repeat policy seconds prep_s positive negative open precision_candidates sha256'.split())
        for source in a.inputs:
            for _ in run(source,a.grids,wr,a.dest,a.repeats):
                f.flush()
