"""Inventory ATOM3D-RSR test LMDB and screen the single-chain ensembles."""
import ast
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from benchmarks.test_split import SEED, index, matching, rna_scale, sites


def inventory(records, output, cache=None):
    groups = defaultdict(list)
    for record in records:
        target, model = ast.literal_eval(record['id'])
        atoms = record['atoms']
        col = {name: i for i, name in enumerate(atoms['columns'])}
        residues = set()
        trace = {}
        for row in atoms['data']:
            base = row[col['resname']].strip()
            if base not in ('A','C','G','U'):
                continue
            key = (row[col['chain']], row[col['residue']], row[col['insertion_code']], base)
            residues.add(key)
            if row[col['name']] == "C3'":
                if key in trace:
                    raise ValueError(f'Duplicate C3-prime in {target}/{model}')
                trace[key] = [row[col[k]] for k in ('x','y','z')]
        keys = tuple(sorted(trace))
        coords = np.array([trace[k] for k in keys], dtype=np.float64)
        if not keys or set(keys)!=residues or not np.isfinite(coords).all():
            raise ValueError(f'Incomplete trace in {target}/{model}')
        groups[target].append((keys,model,coords))

    writer = csv.writer(output)
    writer.writerow('target models unique_ids unique_traces L chains pairs accept reject unresolved'.split())
    for target, items in sorted(groups.items()):
        keys = items[0][0]
        if any(row[0]!=keys for row in items):
            raise ValueError(f'Inconsistent residue correspondence for {target}')
        chains = sorted({key[0] for key in keys})
        coords = np.stack([row[2] for row in items])
        n,length,_ = coords.shape
        pair_count = n*(n-1)//2
        decisions = ['','','']
        if len(chains)==1:
            if cache is not None:
                cache.mkdir(parents=True, exist_ok=True)
                np.savez(cache/(target+".npz"), coords=coords, names=[r[1] for r in items],
                         residues=[key[3] for key in keys])
            poses,features = index(coords,SEED)
            d = rna_scale(length)
            accept = reject = 0
            for i in range(n-1):
                j = np.arange(i+1,n)
                left = np.full(len(j),i)
                low = sites(poses[left],poses[j],d).mean(axis=1)
                high = matching(features,left,j,d,length)
                if np.any(low>high+1e-12):
                    raise ArithmeticError('Inverted score interval')
                accept += np.count_nonzero(low>=.8)
                reject += np.count_nonzero(high<.8)
            decisions = [accept,reject,pair_count-accept-reject]
        unique = len({hashlib.sha256(x.tobytes()).digest() for x in coords})
        writer.writerow([target,n,len({row[1] for row in items}),unique,length,'+'.join(chains),
                         pair_count,*decisions])


if __name__=='__main__':
    import lmdb

    with lmdb.open(str(Path(sys.argv[1])),readonly=True,lock=False) as env, env.begin() as txn:
        count = int(txn.get(b'num_examples'))
        if txn.get(b'serialization_format')!=b'json':
            raise ValueError('Expected ATOM3D JSON records')
        records = (json.loads(gzip.decompress(txn.get(str(i).encode()))) for i in range(count))
        inventory(records,sys.stdout,Path(sys.argv[2]) if len(sys.argv)>2 else None)
