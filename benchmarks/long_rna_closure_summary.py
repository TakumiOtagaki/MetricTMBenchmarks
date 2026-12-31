"""Join the certificates by target and model ID, and audit the 376 saved poses."""
import argparse
import csv
import gzip
import hashlib
from collections import Counter
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.certificate_audit import B,scale_interval
from benchmarks.long_rna_closure import grid,roster
from benchmarks.long_rna_closure_stationary import key


def read_rows(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    keyed={key(r):r for r in rows}
    if len(keyed)!=len(rows):
        raise ValueError(f'duplicate pair in {path}')
    return keyed


def pose_floor(x,y,r):
    a,b,c,w=(int(r[k]) for k in ('qx','qy','qz','qw'))
    n=a*a+b*b+c*c+w*w
    mat=np.array([[n-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w)],
                  [2*(a*b+c*w),n-2*(a*a+c*c),2*(b*c-a*w)],
                  [2*(a*c-b*w),2*(b*c+a*w),n-2*(a*a+b*b)]],dtype=object)
    t=np.array([int(r[k]) for k in ('tx','ty','tz')],dtype=object)
    d=scale_interval(len(x))[0]
    residual=x.astype(object)@mat+n*(t-y)
    bound=0
    for v in residual:
        upper=isqrt(int(v@v))//n+3
        bound+=B*d*d//(d*d+upper*upper)
    return bound


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--prior',type=Path,default=Path('results/long-rna-pools'))
    args=p.parse_args()
    d=args.folder
    todo=set(roster(args.prior))
    cover=read_rows(d/'cover.csv')
    rotation=read_rows(d/'rotation-matching.csv')
    poses=read_rows(d/'witnesses.csv')
    if not todo==set(poses)==set(cover)==set(rotation):
        raise ValueError('expected the entire residual roster')
    stationary={}
    for file in sorted(d.glob('stationary-*.csv')):
        for k,r in read_rows(file).items():
            if k not in todo:
                raise ValueError('unexpected stationary search input')
            if k not in stationary or r['verdict']=='reject':
                stationary[k]=r['verdict']
    initial=Counter()
    with gzip.open(args.prior/'certificates.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['kind']=='lower':
                initial[r['target']]+=1
    counts=Counter()
    with (d/'pairs.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target i j lower_num lower_den rotation_reject cover_reject stationary_verdict final_verdict'.split())
        for k in sorted(todo):
            target,i,j=k
            g=grid(args.cache,target)
            r=poses[k]
            low,den=int(r['lower_num']),int(r['lower_den'])
            if den!=len(g[i])*B or pose_floor(g[i],g[j],r)!=low:
                raise ArithmeticError('rational pose replay failed')
            digest=hashlib.sha256(g[[i,j]].astype('<i8',copy=False).tobytes()).hexdigest()
            if digest!=cover[k]['grid_sha256']:
                raise ArithmeticError('source pair hash mismatch')
            rot=int(rotation[k]['excluded'])
            cov=cover[k]['verdict']=='reject'
            stat=stationary.get(k,'untested')
            if 5*low>=4*den and (rot or cov or stat=='reject'):
                raise ArithmeticError('contradictory certificates')
            stage=('accept' if 5*low>=4*den else 'rotation' if rot else 'cover' if cov
                   else 'stationary' if stat=='reject' else 'open')
            counts[target,stage]+=1
            if not rot and stat=='reject':
                counts[target,'stationary_after_rotation']+=1
            w.writerow([*k,low,den,rot,int(cov),stat,
                        'reject' if stage in ('rotation','cover','stationary') else stage])
    with (args.prior/'replay.csv').open() as f, (d/'summary.csv').open('w',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow('target all_pairs prior_accept prior_reject prior_open new_accept rotation_reject extra_cover_reject extra_stationary_reject stationary_reject_among_rotation_survivors open_after_rotation_stationary final_accept final_reject final_open'.split())
        for r in csv.DictReader(f):
            t=r['target']
            n=int(r['pairs'])
            residual=sum(k[0]==t for k in todo)
            a=initial[t]
            vals=[counts[t,z] for z in ('accept','rotation','cover','stationary','open')]
            a1,rot,cov,stat,open_=vals
            assert sum(vals)==residual
            w.writerow([t,n,a,n-residual-a,residual,a1,rot,cov,stat,counts[t,'stationary_after_rotation'],
                        residual-a1-rot-counts[t,'stationary_after_rotation'],a+a1,n-open_-a-a1,open_])


if __name__=='__main__':
    main()
