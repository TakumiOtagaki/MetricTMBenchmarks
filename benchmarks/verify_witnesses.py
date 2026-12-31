"""Replay saved rational poses against original CIF decimal coordinates."""
import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys

from benchmarks.cif_trace import read_trace
from benchmarks.certificate_audit import OUT, scale_interval

PRECISION = 10**8


def replay(x, y, row, d):
    a,b,c,w = [int(row[k]) for k in ('qx','qy','qz','qw')]
    norm = a*a+b*b+c*c+w*w
    if not norm:
        raise ValueError('zero quaternion')
    vector = [a,b,c]
    translation = [Fraction(int(row[k]),10000) for k in ('tx','ty','tz')]
    total = 0
    for px,py in zip(x,y):
        # Row-vector convention: the transpose rotation acts on a column.
        dot = sum(u*v for u,v in zip(px,vector))
        cross = [vector[(i+1)%3]*px[(i+2)%3]-vector[(i+2)%3]*px[(i+1)%3] for i in range(3)]
        rotated = [((2*w*w-norm)*px[i]+2*dot*vector[i]-2*w*cross[i])/norm for i in range(3)]
        square = sum((r+t-v)**2 for r,t,v in zip(rotated,translation,py))
        total += (PRECISION*d*d)//(d*d+square)
    return Fraction(total,len(x)*PRECISION)


def verify(cache,fasta):
    manifest = defaultdict(list)
    for r in csv.DictReader((OUT/'manifest.csv').open()):
        if r['status']=='ok':
            manifest[r['target']].append(r['sha256'])
    coords = {}
    with (OUT/'witness_replay.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['target','i','j','lower_numerator','lower_denominator'])
        for row in csv.DictReader((OUT/'exact_audit.csv').open()):
            t = row['target']
            seq = ''.join((fasta/(t+'.fasta')).read_text().splitlines()[1:])
            structures = []
            for k in ('i','j'):
                digest = manifest[t][int(row[k])]
                if digest not in coords:
                    _,dec,trace = read_trace((cache/(digest+'.cif')).read_bytes(),seq)
                    if trace is None:
                        raise ValueError(digest)
                    coords[digest] = [[Fraction(v) for v in xyz] for xyz in dec]
                structures.append(coords[digest])
            d = Fraction(scale_interval(len(seq))[0],10000)
            lower = replay(*structures,row,d)
            reported = Fraction(int(row['lower_num']),int(row['denominator']))
            if lower<reported:
                raise ArithmeticError((t,row['i'],row['j'],lower,reported))
            w.writerow([t,row['i'],row['j'],lower.numerator,lower.denominator])


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
