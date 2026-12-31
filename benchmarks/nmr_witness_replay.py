"""Replay deposited NMR conformer and decoy poses on source CIF decimals."""
import argparse
import csv
import gzip
import hashlib
from fractions import Fraction
from math import isqrt
from pathlib import Path

import gemmi

from benchmarks.cif_trace import read_trace
from benchmarks.fractional_pilot import groups
from benchmarks.joint_pose_replay import apply
from benchmarks.certificate_audit import scale_interval


def traces(path, sequence, checksum):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Source checksum mismatch in {path}")
    block = gemmi.cif.read_string(raw.decode()).sole_block()
    atoms = block.find('_atom_site.', ['pdbx_PDB_model_num', 'label_atom_id',
                       'label_seq_id', 'label_comp_id', 'Cartn_x', 'Cartn_y', 'Cartn_z'])
    members = {}
    for model, atom, position, residue, *xyz in atoms:
        if gemmi.cif.as_string(atom) != "C3'":
            continue
        index = int(position) - 1
        sites = members.setdefault(int(model), {})
        if sequence[index] != residue or index in sites:
            raise ValueError((path, model, position))
        sites[index] = tuple(map(Fraction, xyz))
    return {m: [sites[i] for i in range(len(sequence))] for m, sites in members.items()}


def run(a):
    with a.manifest.open() as f:
        native_files = {r['target']: r['native_sha256'] for r in csv.DictReader(f) if r['status']=='included'}
    roster = groups()
    witnesses = {}
    for file in a.scores:
        reader = gzip.open if file.suffix == '.gz' else open
        with reader(file, 'rt') as f:
            for row in csv.DictReader(f):
                if not a.all_poses and 5*int(row['lower_num']) < 4*int(row['lower_den']):
                    continue
                key = (row['target'],row['kind'],int(row['a']),int(row['b']))
                witnesses[key] = row
    with a.output.open('x') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('target kind a b verified_numerator verified_denominator accepted'.split())
        last = None
        for (target, kind, i, j), row in sorted(witnesses.items()):
            if target != last:
                sequence = ''.join((a.fasta/(target+'.fasta')).read_text().splitlines()[1:])
                native = traces(a.natives/(target+'.cif'),sequence,native_files[target])
                decoys = {}
                last = target
            x = native[i]
            if kind == 'native':
                y = native[j]
            elif kind == 'model':
                if j not in decoys:
                    sha = roster[target][j]['sha256']
                    raw = (a.cache/(sha+'.cif')).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != sha:
                        raise ValueError(sha)
                    _, xyz, _ = read_trace(raw,sequence)
                    decoys[j] = [tuple(map(Fraction,p)) for p in xyz]
                y = decoys[j]
            else:
                raise ValueError(kind)
            q = [int(row['q'+k]) for k in 'xyzw']
            t = [Fraction(int(row['t'+k]),int(row.get('translation_den',10000))) for k in 'xyz']
            # The deposited NMR pair nearest the threshold requires the fine scale.
            if a.row_scale:
                d = Fraction(int(row['d_num']), int(row['d_den']))
            elif a.scale is None:
                L = len(x)
                if L >= 30:
                    unit = 10**12
                    d = Fraction(isqrt(9*(2*L-1)*unit**2//50),unit)-Fraction(5,2)
                else:
                    d = Fraction(scale_interval(L)[0],10**4)
            else:
                d = Fraction(a.scale)
            total = 0
            for xi, yi in zip(x,y):
                res = sum((u-v)**2 for u,v in zip(apply(xi,q,t),yi))
                total += int(10**12*d*d/(d*d+res))
            den = len(x)*10**12
            if not a.all_poses and 5*total < 4*den:
                raise ValueError((target,kind,i,j,total,den))
            out.writerow([target,kind,i,j,total,den,int(5*total>=4*den)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('natives','fasta','cache','manifest','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('scores',type=Path,nargs='+')
    scales=parser.add_mutually_exclusive_group()
    scales.add_argument('--scale',type=Fraction)
    scales.add_argument('--row-scale',action='store_true')
    parser.add_argument('--all-poses',action='store_true',help='Recheck even tentative poses below the coarse cutoff.')
    run(parser.parse_args())
