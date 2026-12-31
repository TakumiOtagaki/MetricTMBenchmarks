"""Build coordinate-only inputs for reusing the 42-target classifier on R2454."""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.fractional_source_grids import ARCHIVE_SHA
from benchmarks.test_split import SEED


def prepare(a):
    ids=np.loadtxt(a.roster,dtype=np.int64,ndmin=1)
    with np.load(a.source) as raw:
        if str(raw['source_sha256'])!=ARCHIVE_SHA['R2454']:raise ValueError('incorrect source archive')
        index={v:i for i,v in enumerate(raw['model_id'])}
        ix=[index[k] for k in ids]
        numer=raw['raw_decimal'][ix];denom=raw['raw_unit'][ix]
        co=raw['coarse'][ix];fine=raw['fine'][ix]
    medium=np.zeros_like(co)
    decimals=[]
    for i,(model,units) in enumerate(zip(numer,denom)):
        scale=int(units);digits=len(str(scale))-1
        if 10**digits!=scale:raise ValueError('nondecimal lattice')
        decimals.append([[format(Decimal(int(v)).scaleb(-digits),'f') for v in residue] for residue in model])
        for v in np.ndindex(model.shape):
            medium[(i,*v)]=round(Fraction(int(model[v])*100000,scale))
    a.output.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(a.output/'R2454.npz',coarse=co,fine=fine,medium=medium,coords=numer/denom[:,None,None],
                        decimals=np.asarray(decimals))
    with (a.output/'manifest.csv').open('x') as f:
        w=csv.writer(f);w.writerow(('target','file','models','sites','molecule','seed'))
        w.writerow(('R2454','R2454.npz',len(ids),22,'rna',SEED))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','roster','output'):p.add_argument(k,type=Path)
    prepare(p.parse_args())
