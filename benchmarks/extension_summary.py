"""Merge independently checked pair decisions and measure retrieval with honest denominators."""
import argparse
import csv
import gzip
from collections import Counter
from fractions import Fraction
from pathlib import Path

DEST=Path('results/extended_study')


def identity(row):
    return row['target'],int(row['i']),int(row['j'])


def load(cover):
    proofs={}
    with gzip.open(DEST/'base_replay.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            key=identity(row)
            if key in proofs:raise ValueError('duplicate input pair')
            label=row['integer_label']
            if label in ('A','R'):
                v=Fraction(int(row['numerator']),int(row['denominator']))
                if (v>=Fraction(4,5))!=(label=='A'):raise ValueError('invalid original bound')
            proofs[key]=[label,'original_'+row['policy']]
    with gzip.open(DEST/'fractional/replay.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            if row['method']!='dense_fractional' or int(row['strictly_below_4_over_5'])!=1:continue
            key=identity(row)
            if proofs[key][0]!='U' or 5*int(row['upper_numerator'])>=4*int(row['upper_denominator']):
                raise ValueError('inconsistent dense bound')
            proofs[key]=['R','dense_fractional']
    for path in cover:
        with path.open() as f:
            visited=set()
            for row in csv.DictReader(f):
                key=identity(row)
                if key in visited:raise ValueError(f'duplicate in {path}')
                visited.add(key)
                if row['rejected']=='0':continue
                if row['rejected']!='1' or proofs[key][0]=='A':raise ValueError('inconsistent cover')
                if proofs[key][0]=='U':proofs[key]=['R',path.stem]
    if len(proofs)!=18270: raise ValueError('incomplete test42 dataset')
    return proofs


def recovery(proofs):
    groups={}
    with gzip.open(DEST/'comparator_pairs.csv.gz','rt') as src:
        rows=list(csv.DictReader(src))
        if len(rows)!=len(proofs) or {identity(r) for r in rows}!=set(proofs):raise ValueError('different comparator roster')
        for method in ('qTMclust','RiboSeek@1','RiboSeek@5','RiboSeek@10'):
            groups[method]={identity(r) for r in rows if r[method]=='1'}
    with gzip.open('results/test42/usalign_pairs.csv.gz','rt') as src:
        groups['US-align displayed TM-score >= 0.8']={identity(r) for r in csv.DictReader(src) if Fraction(r['usalign'])>=Fraction(4,5)}
    known=sum(v[0]=='A' for v in proofs.values()); open_total=sum(v[0]=='U' for v in proofs.values())
    for method,selected in groups.items():
        a=sum(proofs[k][0]=='A' for k in selected);u=sum(proofs[k][0]=='U' for k in selected)
        yield [method,len(selected),a,len(selected)-a-u,u,known,open_total,
               a/(known+open_total-u),(a+u)/(known+u),a/len(selected),(a+u)/len(selected)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefix',type=Path);p.add_argument('cover',type=Path,nargs='*')
    p.add_argument('--require-complete',action='store_true')
    a=p.parse_args();proofs=load(a.cover)
    if a.require_complete and any(v[0]=='U' for v in proofs.values()):raise ValueError('some pairs remain open')
    with gzip.open(a.prefix.with_suffix('.pairs.csv.gz'),'xt') as out:
        w=csv.writer(out,lineterminator='\n');w.writerow(['target','i','j','decision','first_proof'])
        w.writerows([*k,*v] for k,v in sorted(proofs.items()))
    with a.prefix.with_suffix('.retrieval.csv').open('x') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow('method returned confirmed_true confirmed_false unknown_returned total_true_known total_open recall_lower recall_upper precision_lower precision_upper'.split())
        w.writerows(recovery(proofs))
    print(Counter(tuple(v) for v in proofs.values()))


if __name__=='__main__':main()
