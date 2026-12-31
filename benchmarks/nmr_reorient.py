"""Replay difficult deposited conformer comparisons after rational changes of axes."""
import argparse
import csv
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.casp16_best_deep import weighted_fn
from benchmarks.casp16_relative import load_relative
from benchmarks.fractional_positive_audit import d_lower
from benchmarks.fractional_quantized import scale_upper
from benchmarks.md_r2454_reorient import exact_grid
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import rna_scale


def coordinates(reader, path, digest, fasta):
    command=[str(reader), '-m', 'benchmarks.nmr_source_decimals', str(path), digest, str(fasta)]
    text=subprocess.check_output(command, text=True)
    return {int(model): [[Fraction(x) for x in point] for point in points]
            for model, points in json.loads(text).items()}


def run(args):
    with args.manifest.open() as stream:
        hashes = {r['target']: r['native_sha256'] for r in csv.DictReader(stream)}
    with args.pairs.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['kind']=='native' and r['rejected']=='0']
    fn = load_relative(args.library) if args.stationary else weighted_fn(args.library)
    fields = 'target kind a b rejected grid_units d_upper orientation rotations translations seconds'.split()
    with args.output.open('x') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        last = None
        for row in rows:
            target = row['target']
            if last != target:
                source = coordinates(args.reader,args.natives/(target+'.cif'), hashes[target], args.fasta/(target+'.fasta'))
                last = target
            x, y = [np.asarray(source[int(row[k])], dtype=object) for k in ('a','b')]
            xf, yf = x.astype(float), y.astype(float)
            d = rna_scale(len(x)) if args.scale is None else float(args.scale)
            w = np.ones((1,len(x)))
            for _ in range(50):
                r,t = poses(xf,yf,w)
                w = (1+np.square((xf@r[0]+t[0]-yf)/d).sum(axis=1)[None])**-2
            weights = np.rint(1024*w[0]).astype(np.int64)
            _,_,axes = np.linalg.svd(yf-yf.mean(axis=0), full_matrices=False)
            basis = axes.T.copy()
            if np.linalg.det(basis)<0:
                basis[:,-1] *= -1
            angles={'interior':[3,5,7,19],'quarter':[7,11,17,13],'identity':[0,0,0,1]}
            shift = Rotation.from_quat(angles[args.orientation]).as_matrix()
            start = perf_counter()
            for units in (1000000,900000,800000,700000,600000,550000,500000,450000,400000,350000,300000,200000,100000,50000,25000,10000):
                if d*units>999999:
                    continue
                a,_ = exact_grid(x,r[0]@basis@shift,units)
                b,_ = exact_grid(y,basis,units)
                if max(np.abs(a).max(),np.abs(b).max())<=10**7:
                    break
            else:
                raise ValueError('source exceeds supported range')
            if args.scale is None:
                dhi=scale_upper(len(x),False,units)
            else:
                dhi=-(-args.scale.numerator*units//args.scale.denominator)
            floor=min(2**62,weighted_floor(a,b,weights))
            stats=np.zeros(4,np.int64)
            if args.stationary:
                dlo=d_lower(len(x),False,units) if args.scale is None else int(args.scale*units)
                state=fn(a,b,np.zeros_like(a),len(x),dlo,dhi,args.nodes,args.depth,stats,4,5,weights,floor)
                if stats[2]:
                    raise ArithmeticError('unexpected comparison-model cut')
            else:
                state=fn(a,b,len(x),dhi,args.nodes,args.depth,stats,4,5,4,weights,floor)
            if state not in (0,1):
                raise ValueError('cover failed')
            writer.writerow(dict(target=target,kind='native',a=row['a'],b=row['b'],rejected=state,
                                 grid_units=units,d_upper=dhi,orientation=args.orientation,rotations=stats[0],
                                 translations=stats[1],seconds=perf_counter()-start))
            stream.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','pairs','natives','fasta','library','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--reader',type=Path,default=Path(sys.executable))
    p.add_argument('--stationary',action='store_true')
    p.add_argument('--orientation',choices=('interior','quarter','identity'),default='interior')
    p.add_argument('--scale',type=Fraction)
    p.add_argument('--nodes',type=int,default=30000)
    p.add_argument('--depth',type=int,default=24)
    run(p.parse_args())
