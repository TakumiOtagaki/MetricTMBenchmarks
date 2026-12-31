"""Compare attained TM-scores from full-chain and half-chain Kabsch starts."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.certificate_audit import scale_interval, transform
from benchmarks.cif_trace import read_trace
from benchmarks.long_rna_pools import load_pool
from benchmarks.test_split import fit, rna_scale, sites
from benchmarks.verify_witnesses import replay


def iterate(x, y, weights, steps, d):
    pose = fit(x, y, weights)
    values = sites(pose, y, d)
    best = values.mean(axis=1)
    saved = pose.copy()
    for _ in range(steps):
        pose = fit(x, y, values[:, :, None]**2)
        values = sites(pose, y, d)
        score = values.mean(axis=1)
        improved = score > best
        saved[improved] = pose[improved]
        best = np.maximum(best,score)
    return best,saved


def parameters(x,z):
    rotation,translation = transform(x,z)
    q = np.rint(Rotation.from_matrix(rotation).as_quat()*10**6).astype(int)
    return dict(zip('qx qy qz qw tx ty tz'.split(),[*q,*np.rint(translation*10000).astype(int)]))


def main(data, extracted, output, medium, verify_all=False):
    targets = ('1IDV','1OSU','1R4H','1RXA','2IXZ','2OJ7','2OJ8')
    if medium:
        targets = ('1KAJ','2NC1','6WLJ')
    output.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(20261216)
    with (output/'sample.csv').open('w') as sample, (output/'verified.csv').open('w') as verified:
        scores = csv.writer(sample,lineterminator='\n')
        scores.writerow(('target','i','j','full10','best_half10'))
        proofs = csv.writer(verified,lineterminator='\n')
        proofs.writerow('target i j full2000 full_pose_floor_at_dhi full_returned_upper half_pose_floor gap_floor half_start full_file other_file full_qx full_qy full_qz full_qw full_tx full_ty full_tz half_qx half_qy half_qz half_qw half_tx half_ty half_tz'.split())
        for t in targets:
            coords,manifest = load_pool(data,extracted,t)
            n,L,_ = coords.shape
            files = {row[1]:row[2] for row in reversed(manifest)}
            seq = ''.join((data/'RNA3D_decoys/level1/fasta'/f'{t}.fasta').read_text().splitlines()[1:])
            assert n==152 and (medium or 5 <= L <= 10)
            d = rna_scale(L)
            dlo,dhi = (Fraction(v,10000) for v in scale_interval(L))
            a,b = np.triu_indices(n,1)
            selected = rng.choice(len(a),128,replace=False)
            a,b = a[selected],b[selected]
            x,y = coords[a],coords[b]
            full = np.ones((1,L,1))
            single,_ = iterate(x,y,full,10,d)
            half = np.full(len(a),-1.)
            best_pose = np.empty_like(x)
            starts = np.zeros(len(a),dtype=int)
            for start in np.unique(np.linspace(0,L-L//2,4,dtype=int)):
                weights = full*0
                weights[:,start:start+L//2] = 1
                score,pose = iterate(x,y,weights,10,d)
                improved = score>half
                best_pose[improved] = pose[improved]
                starts[improved] = start
                half = np.maximum(half,score)
            scores.writerows(zip([t]*len(a),a,b,single,half))
            # Inspect all sampled differences >= 0.10, including cases erased by extra iterations.
            chosen = np.arange(len(a)) if verify_all else np.flatnonzero(half-single>=.1)
            if not len(chosen):
                continue
            long,full_poses = iterate(x[chosen],y[chosen],full,2000,d)
            for j,k in enumerate(chosen):
                files_k = [files[a[k]],files[b[k]]]
                pts = [[[Fraction(v) for v in row] for row in read_trace((extracted/name).read_bytes(),seq)[1]] for name in files_k]
                fp,hp = parameters(x[k],full_poses[j]),parameters(x[k],best_pose[k])
                f = replay(*pts,fp,dhi)
                h = replay(*pts,hp,dlo)
                # Bound the score of the actual saved floating-point coordinates as well.
                units = 10**8
                ticks = 0
                for positioned, target in zip(full_poses[j], pts[1]):
                    sq = sum((Fraction(float(v))-yy)**2 for v,yy in zip(positioned,target))
                    ticks += (units*dhi**2)//(dhi**2+sq)
                returned_upper = Fraction(ticks,units*L) + Fraction(1,units)
                lower = h-max(returned_upper, f+Fraction(1,units))

                if abs(float(f)-long[j])>1e-4 or abs(float(h)-half[k])>1e-4:
                    raise ArithmeticError('pose replay disagreement')
                proofs.writerow([t,a[k],b[k],long[j],f,returned_upper,h,lower,starts[k],*files_k,*fp.values(),*hp.values()])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('data','extracted','output'):
        parser.add_argument(k,type=Path)
    parser.add_argument("--medium",action="store_true")
    parser.add_argument("--verify-all", action="store_true", help="Replay every sampled pair, irrespective of preliminary gain")
    main(**vars(parser.parse_args()))
