"""Stream a reproducible RNA3D-Decoy subset without unpacking the dataset."""
import argparse
import csv
from decimal import Decimal
import hashlib
import random
import tarfile
from collections import defaultdict
from pathlib import Path

from cif_trace import read_trace
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
parser.add_argument('cache', type=Path)
parser.add_argument('--test42', action='store_true')
parser.add_argument('--manifest', type=Path)
args = parser.parse_args()
root, cache = args.root, args.cache
cache.mkdir(parents=True, exist_ok=True)
targets = ('2RO2', '1A60', '1C2X')
split = 'test' if args.test42 else 'train'
if args.test42:
    with open('results/test42/manifest.csv') as source:
        targets = {row['target'] for row in csv.DictReader(source)}
    assert len(targets)==42
count = 6 if args.test42 else 5
groups = defaultdict(list)
with (root / 'level1.models.tsv').open() as f:
    for row in csv.DictReader(f, delimiter='\t'):
        if row['target_id'] in targets:
            groups[row['target_id'], row['method']].append(row['decoy_member'])
rng = random.Random(20261206)
wanted = {}
for (target, method), paths in sorted(groups.items()):
    for name in rng.sample(sorted(set(paths)), min(count, len(set(paths)))):
        wanted[name] = (target, method)
records = []
with tarfile.open(root / 'level1.tar.gz', 'r|gz') as archive:
    for member in archive:
        if member.name not in wanted:
            continue
        target, method = wanted.pop(member.name)
        fasta = root / f'RNA3D_decoys/level1/fasta/{target}.fasta'
        seq = ''.join(fasta.read_text().splitlines()[1:])
        raw = archive.extractfile(member).read()
        chains, decimal_rows, coords = read_trace(raw, seq)
        valid = coords is not None
        digest = hashlib.sha256(raw).hexdigest()
        if valid:
            np.save(cache / (digest+'.npy'), coords)
            if args.test42:
                (cache / (digest+'.cif')).write_bytes(raw)
                # One grid unit equals 10^-4 Angstrom.
                grid = [[int((Decimal(v)*10000).to_integral_value()) for v in row]
                        for row in decimal_rows]
                np.save(cache / (digest+'.grid.npy'), np.array(grid, dtype=np.int64))
        records.append([target,method,member.name,digest,len(seq),','.join(sorted(chains)),
                        'ok' if valid else 'excluded_mapping_or_coordinates'])
        if not wanted:
            break
if wanted:
    raise RuntimeError(f'Missing members: {list(wanted)}')
manifest = args.manifest or Path('results/test42/manifest.csv' if args.test42 else 'results/rna_manifest.csv')
manifest.parent.mkdir(parents=True, exist_ok=True)
with manifest.open('w') as out:
    w = csv.writer(out)
    w.writerow(['target','method','member','sha256','length','label_chains','status'])
    w.writerows(sorted(records))
