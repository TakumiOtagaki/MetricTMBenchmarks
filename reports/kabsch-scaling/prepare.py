"""Materialize the 42 test sets in the same model order as the original comparison."""
import csv
import hashlib
from pathlib import Path
import sys
import tarfile
from collections import defaultdict
import numpy as np
from benchmarks.cif_trace import read_trace

data, cache = map(Path,sys.argv[1:])
cache.mkdir(exist_ok=True)
root = Path(__file__).resolve().parents[2]
with open(root/'results/test42/manifest.csv') as f:
    models = {r['member']:r for r in csv.DictReader(f) if r['status']=='ok'}
xyz = {}
with tarfile.open(data/'level1.tar.gz','r|gz') as arc:
    for member in arc:
        if member.name in models:
            r = models[member.name]
            seq = ''.join((data/'RNA3D_decoys/level1/fasta'/(r['target']+'.fasta')).read_text().splitlines()[1:])
            raw = arc.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest()==r['sha256']
            xyz[member.name] = read_trace(raw,seq)[2]
groups = defaultdict(list)
for name,r in models.items():
    groups[r['target']].append(xyz[name])
assert len(groups)==42
for key,group in groups.items():
    assert len(group)==30
    np.save(cache/(key+'.npy'),np.stack(group))
