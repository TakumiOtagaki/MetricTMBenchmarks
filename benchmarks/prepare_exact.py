"""Prepare coordinate-only RNA3D-Decoy pools for the standalone threshold classifier."""
import argparse
import csv
import hashlib
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.fractional_pilot import groups
from benchmarks.test_split import SEED


def run(a):
    a.out.mkdir(exist_ok=False,parents=True)
    with (a.out/'manifest.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target file models sites molecule seed seconds source_sha256_list'.split())
        for target,models in sorted(groups().items()):
            start=perf_counter()
            seq=''.join((a.fasta/(target+'.fasta')).read_text().splitlines()[1:])
            arrays={scale:[] for scale in (10000,100000,1000000)}
            coords=[];shas=[];decimals=[]
            for r in models:
                sha=r['sha256'];raw=(a.cache/(sha+'.cif')).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError(sha)
                _,dec,x=read_trace(raw,seq)
                if x is None:raise ValueError('lost site correspondence')
                points=[[Fraction(c) for c in site] for site in dec]
                for scale,vec in arrays.items():
                    vec.append([[round(c*scale) for c in row] for row in points])
                coords.append(x);shas.append(sha)
                if a.preserve_decimals:
                    decimals.append(dec)
            name=target+'.npz'
            np.savez_compressed(a.out/name,coords=np.array(coords),coarse=np.array(arrays[10000],np.int64),
                                medium=np.array(arrays[100000],np.int64),fine=np.array(arrays[1000000],np.int64),
                                **({'decimals':np.asarray(decimals)} if a.preserve_decimals else {}))
            w.writerow([target,name,len(models),len(seq),'rna',SEED+int(target,36),perf_counter()-start,' '.join(shas)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','fasta','out'):p.add_argument(key,type=Path)
    p.add_argument('--preserve-decimals',action='store_true',help='Retain literal coordinate tokens for exact changes of axes.')
    run(p.parse_args())
