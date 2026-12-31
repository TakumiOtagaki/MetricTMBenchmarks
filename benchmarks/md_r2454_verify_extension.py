"""Replay each full-pool quartet decision from exact decimal CIF coordinates."""
import argparse
import csv
import gzip
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np

from benchmarks.fractional_audit import UNIT,edge_lower
from benchmarks.fractional_source_grids import archived_decimals
from benchmarks.md_top_pairs import box_test
from benchmarks.md_verify_quartet import place,score


def replay(archive,library,folder):
    with (folder/'quartet_poses.csv').open() as f:
        quartet={r['archive_id'] for r in csv.DictReader(f)}
    with gzip.open(folder/'full_pool_fractional.csv.gz','rt') as f:
        fractional={r['model']:r for r in csv.DictReader(f)}
    with (folder/'full_pool_extensions.csv').open() as f:
        remaining={r['model']:r for r in csv.DictReader(f)}
    if len(fractional)+len(remaining)!=9041 or (fractional.keys()&remaining.keys()) or quartet&(fractional.keys()|remaining.keys()):
        raise ValueError('Decision rosters overlap or are incomplete')
    positives={k for k,r in remaining.items() if r['outcome']=='extends'}
    if any(r['outcome'] not in ('extends','excluded') for r in remaining.values()):
        raise ValueError('Unresolved full-pool leaves')
    terms={}
    wanted={}
    for key,r in fractional.items():
        group=r['failed_against']
        row=[tuple(map(int,s.split('-'))) for s in r['edge_terms'].split()]
        deg=[0]*22
        for a,b,c in row:
            if not 0<=a<b<22 or c not in (1,2):
                raise ArithmeticError('Invalid fractional edge')
            deg[a]+=c
            deg[b]+=c
        if max(deg)>2 or len(row)!=len(set((a,b) for a,b,c in row)):
            raise ArithmeticError('Infeasible source matching')
        if group not in quartet:
            raise ArithmeticError('Source exclusion uses an outside model')
        wanted[key]={(a,b) for a,b,c in row}
        wanted.setdefault(group,set()).update(wanted[key])
        terms[key]=row
    length_unit=10**12
    exact_lengths={}
    raw={}
    grids={}
    all_ids=set(fractional)|set(remaining)|quartet
    seen=set()
    for key,decimal in archived_decimals('R2454',archive,all_ids):
        if key in seen:
            raise ValueError('Duplicate source archive member')
        seen.add(key)
        x=np.array([[Fraction(v) for v in p] for p in decimal],dtype=object)
        if key in wanted:
            lengths={}
            for a,b in wanted[key]:
                sq=sum(t*t for t in x[a]-x[b])
                lengths[a,b]=isqrt(sq.numerator*length_unit**2//sq.denominator)
            exact_lengths[key]=lengths
        if key in remaining or key in quartet:
            g=np.array([[round(v*300000) for v in p] for p in x],dtype=np.int64)
            grids[key]=g-(g.min(axis=0)+g.max(axis=0))//2
        if key in positives or key in quartet:
            raw[key]=decimal
    if all_ids!=seen:
        raise ArithmeticError('Missing original source entries')
    closest=Fraction(0)
    for key,r in fractional.items():
        group=r['failed_against']
        total=0
        for a,b,c in terms[key]:
            gap=max(0,abs(exact_lengths[key][a,b]-exact_lengths[group][a,b])-1)
            total+=c*edge_lower(gap,3*length_unit//5)
        hi=1-Fraction(total,44*UNIT)
        if hi>=Fraction(4,5) or 5*int(r['upper_num'])>=4*int(r['upper_den']):
            raise ArithmeticError('Unable to prove a reported fractional exclusion directly')
        closest=max(closest,hi)
    with (folder/'full_pool_cover.csv').open() as f:
        witnesses={r['model']:r for r in csv.DictReader(f) if int(r['rejected'])}
    excluded={k for k in remaining if k not in positives}
    if set(witnesses)!=excluded:
        raise ArithmeticError('Missing rigid-cover certificates')
    fn=box_test(library)
    for key,r in witnesses.items():
        member=r['member']
        if member not in quartet or member!=remaining[key]['failed_against']:
            raise ArithmeticError('Wrong quartet member in rigid certificate')
        stats=np.zeros(4,dtype=np.int64)
        ret=fn(grids[key],grids[member],22,180000,int(r['nodes']),int(r['depth']),stats,
               4,5,int(r['mode']))
        if ret!=1:
            raise ArithmeticError('Rigid source replay did not reject')
    with (folder/'full_pool_pose_trials.csv').open() as f:
        witnesses=[r for r in csv.DictReader(f) if r['model'] in positives and int(r['accepted'])]
    edges=set()
    precision=10**12
    with (folder/'full_pool_new_member_exact.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('model','quartet_member','floor_numerator','denominator'))
        for r in witnesses:
            k,j=r['model'],r['member']
            x=place(r,raw[k])
            y=np.array([[Fraction(v) for v in p] for p in raw[j]],dtype=object)
            val=score(x,y)
            if not val>=Fraction(int(r['lower_num']),int(r['lower_den']))>=Fraction(4,5):
                raise ArithmeticError('Proposed pose fails on the exact source coordinates')
            w.writerow((k,j,val.numerator*precision//val.denominator,precision))
            edges.add((k,j))
    if edges!={(k,j) for k in positives for j in quartet}:
        raise ArithmeticError('Incomplete set of new-member witnesses')
    with (folder/'full_pool_independent.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('source_models','outside_quartet','fractional_replays','largest_replayed_fractional_upper',
                    'rigid_replays','complete_new_members','new_member_exact_poses'))
        w.writerow((len(seen),len(seen)-4,len(fractional),float(closest),len(excluded),len(positives),len(edges)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','library','folder'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    replay(a.archive,a.library,a.folder)
