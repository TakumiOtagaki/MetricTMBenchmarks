"""Replay integer and half-integer edge certificates against original mmCIF decimals."""
import argparse
import csv
import gzip
import hashlib
from collections import Counter
from decimal import Decimal
from math import isqrt
from pathlib import Path

from benchmarks.fractional_pilot import DEST, groups

GRID = 10**6
UNIT = 10**8


def scale_upper(n):
    for cutoff,tenths in [(11,3),(15,4),(19,5),(23,6),(29,7)]:
        if n <= cutoff:
            return tenths*(GRID//10)
    return isqrt(9*GRID**2*(2*n-1)//50)+1-5*GRID//2


def edge_lower(g, d):
    if 3*g*g <= 4*d*d:
        return (2*UNIT*g*g)//(4*d*d+g*g)
    t = g*g + 4*d*d
    floor = isqrt(t)
    ceil = floor + (floor*floor != t)
    return UNIT*(3*g-ceil)//(2*g)


def rounded_coordinate(value,scale):
    """Round an exact finite decimal onto the grid, with ties going to even."""
    num,den=Decimal(value).as_integer_ratio()
    quo,rem=divmod(num*scale,den)
    return quo+int(2*rem>den or (2*rem==den and quo%2!=0))


def lengths(decimal_coordinates):
    grid = [tuple(rounded_coordinate(c,GRID) for c in row)
            for row in decimal_coordinates]
    return {(i,j):isqrt(sum((a-b)**2 for a,b in zip(x,grid[j])))
            for i,x in enumerate(grid) for j in range(i+1,len(grid))}


def replay(terms, x, y, n, d):
    degree = [0]*n
    shortfall = 0
    seen = set()
    for term in terms.split():
        i,j,c = map(int,term.split('-'))
        if not (0 <= i < j < n and c in (1,2) and (i,j) not in seen):
            raise ValueError('bad fractional edge')
        seen.add((i,j))
        degree[i] += c
        degree[j] += c
        gap = max(0,abs(int(x[i,j])-int(y[i,j]))-5)
        shortfall += c*edge_lower(gap,d)
    if max(degree)>2:
        raise ValueError('degree constraint violated')
    den = 2*n*UNIT
    return den-shortfall,den


def audit(cache, fasta, dest):
    from benchmarks.cif_trace import read_trace
    counts = Counter()
    with gzip.open(dest/'witnesses.csv.gz','rt') as f, gzip.open(dest/'replay.csv.gz','wt') as out:
        reader = csv.DictReader(f)
        writer = csv.writer(out)
        writer.writerow(['target','i','j','method','upper_numerator','upper_denominator','strictly_below_4_over_5'])
        models = groups()
        last = None
        for row in reader:
            t = row['target']
            if t != last:
                last = t
                seq = ''.join(s.strip() for s in (fasta/(t+'.fasta')).read_text().splitlines() if not s.startswith('>'))
                matrix = []
                for member in models[t]:
                    sha = member['sha256']
                    raw = (cache/(sha+'.cif')).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != sha:
                        raise ValueError('digest mismatch')
                    _,dec,coords = read_trace(raw,seq)
                    if coords is None or len(dec) != int(member['length']):
                        raise ValueError('trace mismatch')
                    matrix.append(lengths(dec))
                n = len(seq)
                d = scale_upper(n)
            i,j = int(row['i']), int(row['j'])
            a,b = replay(row['residue_i-residue_j-numerator'],matrix[i],matrix[j],n,d)
            verified = 5*a < 4*b
            if a/b + 1e-12 < float(row['upper']):
                raise ValueError('integer bound tighter than claimed float bound')
            writer.writerow([t,i,j,row['method'],a,b,int(verified)])
            counts[row['method'],verified] += 1
    print(counts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('fasta',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    args = p.parse_args()
    audit(args.cache,args.fasta,args.output)
