"""Test the existing shared-frame lower bound on the same sampled structure pairs."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np
from benchmarks.certificate_audit import scale_interval, transform
from benchmarks.cif_trace import read_trace
from benchmarks.long_rna_pools import load_pool
from benchmarks.rna_pose_gaps import iterate, parameters
from benchmarks.test_split import SEED, fit, rna_scale, sites
from benchmarks.verify_witnesses import replay


def main(data, extracted, folder):
    with (folder/'sample.csv').open() as f:
        pairs = list(csv.DictReader(f))
    with (folder/'common-frame.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('target i j pivot full10 frame gap_lower_vs_full2000'.split())
        for t in sorted({r['target'] for r in pairs}):
            xyz, manifest = load_pool(data,extracted,t)
            n,L,_ = xyz.shape
            pivot = np.random.default_rng(SEED).integers(n)
            d = rna_scale(L)
            dlo,dhi = (Fraction(z,10000) for z in scale_interval(L))
            seq = ''.join((data/'RNA3D_decoys/level1/fasta'/f'{t}.fasta').read_text().splitlines()[1:])
            files = {row[1]:row[2] for row in reversed(manifest)}
            placed = fit(xyz,xyz[pivot:pivot+1],np.ones((1,L,1)))
            for r in (r for r in pairs if r['target']==t):
                i,j = int(r['i']),int(r['j'])
                score = sites(placed[i:i+1],placed[j:j+1],d).mean()
                gap = ''
                if score-float(r['full10'])>=.1:
                    long,z = iterate(xyz[i:i+1],xyz[j:j+1],np.ones((1,L,1)),2000,d)
                    rot,tr = transform(placed[j],xyz[j])
                    witness = parameters(xyz[i],placed[i]@rot+tr)
                    px,py = [[[Fraction(v) for v in row] for row in read_trace((extracted/files[k]).read_bytes(),seq)[1]] for k in (i,j)]
                    lo = replay(px,py,witness,dlo)
                    upper = Fraction(1,10**8) + sum((10**8*dhi**2)//(dhi**2+sum((Fraction(float(v))-yy)**2 for v,yy in zip(point,target))) for point,target in zip(z[0],py))/Fraction(L*10**8)
                    gap = lo-upper
                out.writerow([t,i,j,pivot,r['full10'],score,gap])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','extracted','folder'):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
