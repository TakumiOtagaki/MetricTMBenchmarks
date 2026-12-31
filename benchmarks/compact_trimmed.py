"""Compact and expand block certificates without retaining a number for every half-mask."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.full_trimmed_audit import block_table
from benchmarks.trimmed_envelope_audit import horn_from_sums
from benchmarks.trimmed_whole_audit import compact_sums


def compact(proof):
    if isinstance(proof,dict):
        return proof
    blocks,full=proof
    reduced=[]
    for partition in blocks:
        halves=[]
        for sites,table in partition:
            n=len(sites)
            low=[None]*(n+1)
            sizes=np.zeros(2**n,dtype=np.uint8)
            for bit in range(n):
                step=1<<bit
                sizes[step:2*step]=sizes[:step]+1
            table=np.asarray(table,dtype=np.int64)
            for k in range(n+1):
                low[k]=int(table[sizes==k].min())
            halves.append([sites,low])
        reduced.append(halves)
    return {'block_minima':reduced,'full_thresholds':full}


def expand(x,y,proof):
    if not isinstance(proof,dict):
        return proof
    stats=compact_sums(x,y)
    blocks=[]
    for partition in proof['block_minima']:
        if len(partition)!=2 or sorted(partition[0][0]+partition[1][0])!=list(range(len(x))):
            raise ValueError('invalid compact block partition')
        halves=[]
        for sites,low in partition:
            if len(low)!=len(sites)+1 or min(low)<0:
                raise ValueError('invalid compact cardinality table')
            sizes,values,certified=block_table(stats,sites)
            for k,target in enumerate(low):
                ids=np.flatnonzero(sizes==k)
                for j in ids[certified[ids]<target]:
                    if not horn_from_sums(values[j],k,target):
                        raise ArithmeticError('compact half lower threshold fails')
                    certified[j]=target
                # Preserve the declared half-cardinality minimum in the final
                # score calculation; other values only accelerate full checks.
                certified[ids[np.argmin(certified[ids])]]=target
            halves.append([sites,certified.tolist()])
        blocks.append(halves)
    return blocks,proof['full_thresholds']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('input',type=Path)
    args=p.parse_args()
    csv.field_size_limit(32*1024*1024)
    with gzip.open(args.input,'rt') as src,gzip.open(args.out,'xt',newline='') as out:
        reader=csv.DictReader(src)
        w=csv.DictWriter(out,reader.fieldnames,lineterminator='\n')
        w.writeheader()
        for r in reader:
            if r['mode'] in ['envelope','prefix','lower']:
                r['proof']=json.dumps(compact(json.loads(r['proof'])),separators=(',',':'))
            w.writerow(r)


if __name__=='__main__':
    main()
