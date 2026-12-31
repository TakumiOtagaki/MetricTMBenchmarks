"""Replay the four common placements directly from decimal CIF coordinates."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.fractional_source_grids import archived_decimals


def place(row, positions):
    q=np.array([int(row[k]) for k in ('qx','qy','qz')],dtype=object)
    w=int(row['qw'])
    norm=sum(t*t for t in q)+w*w
    trans=np.array([Fraction(int(row[k]),int(row['translation_den']))
                    for k in ('tx','ty','tz')],dtype=object)
    result=[]
    for p in positions:
        x=np.array(list(map(Fraction,p)),dtype=object)
        cross=np.cross(q,x)
        result.append(x+2*(np.cross(q,cross)-w*cross)/norm+trans)
    return np.stack(result)


def score(x,y):
    d2=Fraction(9,25)
    return sum(d2/(d2+sum((a-b)**2)) for a,b in zip(x,y))/len(x)


def run(archive,folder):
    with (folder/'quartet_poses.csv').open() as f:
        records={r['archive_id']:r for r in csv.DictReader(f)}
    coords={}
    for identifier,decimals in archived_decimals('R2454',archive,set(records)):
        if identifier in coords:
            raise ValueError('Duplicate source model')
        coords[identifier]=place(records[identifier],decimals)
    if set(coords)!=set(records):
        raise ValueError('Incomplete archive read')
    with (folder/'quartet_scores.csv').open() as f:
        claimed={(r['archive_i'],r['archive_j']):Fraction(int(r['lower_num']),int(r['lower_den']))
                 for r in csv.DictReader(f)}
    models=sorted(records,key=int)
    coords['mean']=sum((coords[k] for k in models),np.zeros((22,3),dtype=object))/4
    scale=10**12
    with (folder/'quartet_exact_scores.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('first','second','floor_numerator','denominator'))
        for i,j in [*combinations(models,2),*((k,'mean') for k in models)]:
            val=score(coords[i],coords[j])
            if j!='mean' and not val>=claimed[i,j]>=Fraction(4,5):
                raise ArithmeticError('Direct source replay does not support the recorded witness')
            writer.writerow((i,j,val.numerator*scale//val.denominator,scale))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive',type=Path)
    ap.add_argument('folder',type=Path)
    a=ap.parse_args()
    run(a.archive,a.folder)
