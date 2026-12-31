"""Reproduce Figure 1A and check the attainable score on the original decimals."""
import csv
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.cif_trace import read_trace
from benchmarks.test_split import OUT, sites
from benchmarks.verify_witnesses import replay


def example(cache, fasta, binary):
    with (OUT/'manifest.csv').open() as f:
        paths = [cache/(r['sha256']+'.cif') for r in csv.DictReader(f)
                 if r['target'] == '1HS1' and r['status'] == 'ok'][10:12]
    seq = ''.join((fasta/'1HS1.fasta').read_text().splitlines()[1:])
    (_, sx, x), (_, sy, y) = [read_trace(path.read_bytes(), seq) for path in paths]
    with tempfile.TemporaryDirectory() as folder:
        matrix = Path(folder)/'matrix'
        subprocess.run([binary, *paths, '-mol', 'RNA', '-TMscore', '1', '-m', matrix],
                       check=True, stdout=subprocess.DEVNULL)
        m = np.loadtxt(matrix, skiprows=2, max_rows=3)
    us = sites((x@m[:, 2:].T + m[:, 1])[None], y[None], .4)[0]
    weights = np.ones(len(x))
    for _ in range(11):
        cx, cy = (np.average(z, weights=weights, axis=0) for z in (x, y))
        u, _, vt = np.linalg.svd(((x-cx)*weights[:, None]).T @ (y-cy))
        if np.linalg.det(u@vt) < 0:
            u[:, -1] *= -1
        rot = u@vt
        t = cy - cx@rot
        q = sites((x@rot+t)[None], y[None], .4)[0]
        weights = q**2
    quat = np.rint(Rotation.from_matrix(rot).as_quat()*1e9)
    row = dict(zip('qx qy qz qw tx ty tz'.split(), np.r_[quat, np.rint(t*10000)].astype(int)))
    def exact(raw):
        return [list(map(Fraction, xyz)) for xyz in raw]
    lower = replay(exact(sx), exact(sy), row, Fraction(2, 5))
    assert lower >= Fraction('0.8032')
    print('Attained lower bound', lower, float(lower))
    np.savetxt(OUT/'1hs1-sites.csv', np.c_[np.arange(1, len(x)+1), us, q], delimiter=',',
               header='site,usalign,reweighted', comments='', fmt=['%d','%.12f','%.12f'])


if __name__ == '__main__':
    example(*map(Path, sys.argv[1:]))
