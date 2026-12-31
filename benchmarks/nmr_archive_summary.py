"""Validate complete NMR rosters and join the two scale controls by deposited ID."""
import argparse
import csv
import gzip
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from benchmarks.nmr_thresholds import classification


def read_records(path):
    reader=gzip.open if path.suffix=='.gz' else open
    with reader(path,'rt') as f:
        yield from csv.DictReader(f)


def read_graph(src, updates):
    labels={}
    def key(row):
        return (row['target'],row['kind'],int(row['a']),int(row['b']))
    for row in read_records(src):
        k=key(row)
        if k in labels:
            raise ValueError('duplicate source pair')
        labels[k]=classification(row)
    for file in updates:
        for row in read_records(file):
            k=key(row)
            label='R' if int(row.get('rejected',0)) else ('A' if int(row.get('accepted',0)) else 'U')
            if k not in labels:
                raise ValueError(('absent source pair',k))
            if label!='U':
                if labels[k] not in ('U',label):
                    raise ValueError(('inconsistent decision',k))
                labels[k]=label
    return labels


def control(a):
    std=read_graph(a.standard,a.standard_updates)
    d2=read_graph(a.fixed,a.fixed_updates)
    if std.keys()!=d2.keys():
        raise ValueError('two score scales have different input pairs')
    roster=list(read_records(a.manifest))
    expected=set()
    with a.output.open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target sites conformers comparison pairs standard_A standard_R standard_U fixed_A fixed_R fixed_U both_A both_R only_standard only_fixed ambiguous'.split())
        for row in roster:
            if row['status']!='included':
                continue
            t=row['target']
            N=int(row['deposited_models'])
            conf=range(1,N+1)
            selections={'first_two':[('native',1,2)]}
            if not a.first_only:
                selections['all_deposited']=[('native',i,j) for i,j in combinations(conf,2)]
                if a.decoys:
                    selections['all_predictions']=[('model',i,j) for i,j in product(conf,range(30))]
            for name,items in selections.items():
                keys=[(t,*u) for u in items]
                expected.update(keys)
                counter=Counter((std[k],d2[k]) for k in keys)
                # d(L)<2 Å up to L=56 and d(L)>2 Å from L=57.
                # Each fixed-pose score increases with d, hence so does its optimum.
                impossible=('A','R') if int(row['length'])<=56 else ('R','A')
                if counter[impossible]:
                    raise ValueError(('score decreased as its scale increased',t))
                s=Counter(std[k] for k in keys)
                d=Counter(d2[k] for k in keys)
                w.writerow([t,row['length'],N,name,len(keys),*[s[c] for c in 'ARU'],*[d[c] for c in 'ARU'],
                            counter['A','A'],counter['R','R'],counter['A','R'],counter['R','A'],
                            sum(n for pair,n in counter.items() if 'U' in pair)])
    if expected!=set(std):
        raise ValueError('source includes unexpected pairs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('manifest','standard','fixed','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--standard-updates',type=Path,nargs='*',default=[])
    p.add_argument('--fixed-updates',type=Path,nargs='*',default=[])
    p.add_argument('--first-only',action='store_true')
    p.add_argument('--decoys',action='store_true')
    control(p.parse_args())
