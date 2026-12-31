"""Check every T1284 representative assignment on the original decimal C-alpha coordinates."""
import csv
import gzip
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.certificate_audit import transform
from benchmarks.test_split import SEED, fit

UNIT = 10**8
SCORE_UNIT = 10**8


def original_grid(archive):
    cells = {}
    with tarfile.open(archive,'r|gz') as members:
        for m in members:
            if not m.isfile() or not m.name.endswith('.pdb'):
                continue
            sites = []
            for line in members.extractfile(m):
                if line.startswith(b'ATOM  ') and line[12:16].strip()==b'CA':
                    xyz = []
                    for start in (30,38,46):
                        value = line[start:start+8].strip()
                        if value[-4:-3]!=b'.' or not value[-3:].isdigit():
                            raise ValueError('Expected three PDB decimal places')
                        xyz.append(int(value.replace(b'.',b'')))
                    sites.append(xyz)
            cells[m.name] = np.asarray(sites,dtype=np.int64)
    return cells


def witness(x,y,q,t,d):
    a,b,c,w = q
    norm = sum(k*k for k in q)
    if not norm:
        raise ValueError('Zero quaternion')
    mat = np.array([[norm-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                    [2*(a*b+c*w),norm-2*(a*a+c*c),2*(b*c-a*w)],
                    [2*(a*c-b*w),2*(b*c+a*w),norm-2*(a*a+b*b)]],dtype=object)
    # Source coordinates are exact multiples of 0.001 Angstrom.
    factor = UNIT//1000
    residual = (x.astype(object)@mat)*factor + (np.asarray(t,dtype=object)-y.astype(object)*factor)*norm
    squares = (residual**2).sum(axis=1)
    scale_sq = (d*norm)**2
    return int(sum(SCORE_UNIT*scale_sq//(scale_sq+s) for s in squares))


def main(archive,cache,out):
    with np.load(cache) as z:
        names,coords = z['names'],z['coords']
    n,length,_ = coords.shape
    d = int((1.24*np.cbrt(length-15)-1.8)*UNIT)
    left = 100*d+180*UNIT
    right = (124*UNIT)**3*(length-15)
    if not left**3<=right<(left+100)**3:
        raise ValueError('Invalid lower bound on protein distance scale')
    grid = original_grid(archive)
    for k,name in enumerate(names):
        np.testing.assert_array_equal(grid[name],np.rint(coords[k]*1000))
    pivot = np.random.default_rng(SEED).integers(n)
    poses = fit(coords,coords[pivot:pivot+1],np.ones((1,length,1)))
    transforms = {name:transform(x,z) for name,x,z in zip(names,coords,poses)}
    seen = set()
    den = length*SCORE_UNIT
    with gzip.open(out/'cover.csv.gz','rt') as f, gzip.open(out/'T1284_cover_witnesses.csv.gz','wt') as g:
        writer = csv.writer(g)
        writer.writerow('model representative lower_numerator denominator qx qy qz qw tx ty tz'.split())
        for row in csv.DictReader(f):
            if row['target']!='T1284':
                continue
            model,rep = row['model'],row['representative']
            rx,tx = transforms[model]
            ry,ty = transforms[rep]
            q = tuple(map(int,np.rint(Rotation.from_matrix(rx@ry.T).as_quat()*UNIT)))
            t = tuple(map(int,np.rint(((tx-ty)@ry.T)*UNIT)))
            num = witness(grid[model],grid[rep],q,t,d)
            if model in seen or 5*num<4*den:
                raise ArithmeticError((model,rep,num,den))
            seen.add(model)
            writer.writerow([model,rep,num,den,*q,*t])
    if seen!=set(names):
        raise ValueError('Incomplete cover')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
