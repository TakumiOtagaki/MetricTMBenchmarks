"""Compare native NMR conformers by optimal C3-prime RMSD in angstroms."""
import argparse
import csv
from pathlib import Path
import numpy as np
from benchmarks.test_split import fit,rna_scale


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    with np.load(a.cache) as data,a.output.open('x') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow('target a b sites scale rmsd_angstrom rmsd_over_scale'.split())
        for key in sorted(k for k in data.files if k.endswith('_native')):
            t=key[:-7];x=data[key];L=x.shape[1];d=rna_scale(L)
            i,j=np.triu_indices(len(x),1)
            z=fit(x[i],x[j],np.ones((1,L,1)))
            rms=np.sqrt(np.square(z-x[j]).sum(axis=2).mean(axis=1))
            w.writerows([t,1+a,1+b,L,d,r,r/d] for a,b,r in zip(i,j,rms))
