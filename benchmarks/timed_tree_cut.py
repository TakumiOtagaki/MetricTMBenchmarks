"""Fit only pairs capable of participating in a five-start complete-linkage cut."""
import argparse
import csv
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.cluster.hierarchy import linkage

from benchmarks.adk_tree_compare import measured_vector
from benchmarks.fractional_quantized import UNIT
from benchmarks.test_split import SEED,rna_scale
from benchmarks.threshold_kabsch import compile_exclusion,block_features
from benchmarks.certificate_audit import scale_interval


def prefix(z,cut):
    return z[z[:,2]<=cut]


def run(cache,out,target,reverse=False):
    with np.load(cache/f'{target}.npz') as src:
        xyz,grid=src['xyz'],src['grid']
    n,L,_=xyz.shape
    with np.load(out/f'{target}.npz') as data:
        reference=data['five']
    a,b=np.triu_indices(n,1)
    threshold=np.sqrt(.2)
    expected=prefix(linkage(reference,method='complete'),threshold)
    exclude=compile_exclusion()
    starts=[None,*np.linspace(0,L-L//2,4,dtype=int)]
    filename=f'{target}-cut-reverse.csv' if reverse else f'{target}-cut.csv'
    modes=('screen','all') if target in ('7PTK','7PTQ','7QDU') else ('all','screen')
    with (out/filename).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target mode pairs directly_scored merges cpu_s wall_s'.split())
        for mode in (modes[::-1] if reverse else modes):
            begin,wall=process_time(),perf_counter()
            mask=np.ones(len(a),bool)
            if mode=='screen':
                feat=block_features(grid,np.random.default_rng(SEED).permutation(L))
                mask=~exclude(feat,a,b,scale_interval(L)[1],UNIT*L//5)
            vec=np.ones(len(a))
            if mask.any():
                vec[mask],_=measured_vector(xyz,a[mask],b[mask],starts,rna_scale(L))
            z=prefix(linkage(vec,method='complete'),threshold)
            cpu,elapsed=process_time()-begin,perf_counter()-wall
            # Identical score function; SVD may differ at machine precision for a different batch.
            assert np.allclose(reference[mask],vec[mask],rtol=0,atol=1e-10)
            assert np.array_equal(z[:,:2],expected[:,:2]) and np.allclose(z,expected,rtol=0,atol=1e-10)
            w.writerow([target,mode,len(a),int(mask.sum()),len(z),cpu,elapsed]);f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('out',type=Path);p.add_argument('target')
    p.add_argument('--reverse',action='store_true')
    run(**vars(p.parse_args()))
