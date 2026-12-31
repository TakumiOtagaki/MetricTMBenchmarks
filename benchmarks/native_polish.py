"""Measure ten squared-score Kabsch updates from a US-align pose, fixed C3' pairs."""
import csv
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.native_order import HERE, rows
from benchmarks.test_split import fit, sites, rna_scale


def read(raw):
    data = {}
    for s in raw.decode().splitlines():
        if s.startswith(('ATOM  ', 'HETATM')) and s[12:16].strip() == "C3'":
            i = int(s[22:26])
            assert i not in data and s[16] == s[26] == ' '
            data[i] = (s[17:20].strip(), [float(s[j:j+8]) for j in (30,38,46)])
    return data


def trace(path, data, ref):
    coords = []
    with path.open('w') as f:
        for k, i in enumerate(sorted(ref), 1):
            base, point = data[i]
            assert base == ref[i][0]
            coords.append(point)
            x, y, z = point
            f.write(f"ATOM  {k:5d}  C3' {base:>3} A{k:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
        f.write('END\n')
    return np.array(coords)[None]


def polish(x, y, pose, d):
    scores = [sites(pose, y, d).mean()]
    for _ in range(10):
        pose = fit(x, y, sites(pose, y, d)[:, :, None]**2)
        scores.append(sites(pose, y, d).mean())
    assert min(np.diff(scores)) > -1e-10
    return scores[0], scores[-1]


def measure(root, binary, out):
    targets = defaultdict(set)
    for row in rows(HERE / 'bounds.csv'):
        targets[row['target']].add(row['model'])
    with TemporaryDirectory() as temp, out.open('w') as f:
        model, native, mat = [Path(temp)/p for p in ('model.pdb','ref.pdb','rot.txt')]
        w = csv.writer(f, lineterminator='\n')
        w.writerow('target model usalign usalign_plus_10 kabsch kabsch_plus_10'.split())
        for target, names in sorted(targets.items()):
            ref = read((root/'Targets_RNA'/(target+'.pdb')).read_bytes())
            y = trace(native, ref, ref)
            n = len(ref)
            d = rna_scale(n)
            with tarfile.open(root/'submissions'/(target+'.tar.gz')) as archive:
                for member in archive:
                    name = Path(member.name).name
                    if name not in names:
                        continue
                    names.remove(name)
                    x = trace(model, read(archive.extractfile(member).read()), ref)
                    mat.unlink(missing_ok=True)
                    text = subprocess.check_output([binary, model, native, '-mol', 'RNA',
                        '-TMscore', '1', '-outfmt', '2', '-m', mat], text=True)
                    score = text.splitlines()[-1].split()
                    assert list(map(int,score[-3:])) == [n]*3
                    a = np.loadtxt(mat, skiprows=2, max_rows=3)
                    u, _, vt = np.linalg.svd(a[:,2:])
                    r = u @ vt
                    assert np.linalg.det(r) > 0
                    us = polish(x, y, x @ r.T + a[:,1], d)
                    assert abs(us[0]-float(score[3])) < 0.000051
                    base = polish(x, y, fit(x, y, np.ones((1,n,1))), d)
                    w.writerow([target,name,*us,*base])
            assert not names
            f.flush()


if __name__ == '__main__':
    measure(Path(sys.argv[1]), Path(sys.argv[2]).resolve(), HERE / 'polish.csv')
