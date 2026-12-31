"""Paired elapsed times for Table 1. Run as a module with cache, FASTA and output paths."""
import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.test_split import OUT, SEED, fit, refinement, rna_scale, run, sites


def all_pairs(coords, d):
    i, j = np.triu_indices(len(coords), 1)
    x, y = coords[i], coords[j]
    initial = sites(fit(x, y, np.ones((1, len(x[0]), 1))), y, d)
    return refinement(x, y, d, initial) >= .8


def benchmark(cache, fasta, output):
    groups = defaultdict(list)
    with (OUT / 'manifest.csv').open() as f:
        for row in csv.DictReader(f):
            if row['status'] == 'ok':
                groups[row['target']].append(cache / (row['sha256'] + '.cif'))
    expected = defaultdict(dict)
    with gzip.open(OUT / 'pairs.csv.gz', 'rt') as f:
        for row in csv.DictReader(f):
            if row['scale'] == 'rna':
                ij = int(row['i']), int(row['j'])
                positive = max(float(row['common']), float(row['refined'])) >= .8
                expected[row['target']][ij] = 1 if positive else -1 if float(row['match']) < .8 else 0
    with output.open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('target repeat method elapsed_s accepted excluded open'.split())
        for index, (target, paths) in enumerate(sorted(groups.items())):
            labels = np.array([v for _, v in sorted(expected[target].items())])
            for repeat in range(3):
                methods = ['all', 'screened']
                if (index + repeat) % 2:
                    methods.reverse()
                for method in methods:
                    start = perf_counter()
                    seq = ''.join((fasta / (target + '.fasta')).read_text().splitlines()[1:])
                    coords = np.stack([read_trace(p.read_bytes(), seq)[2] for p in paths])
                    d = rna_scale(len(seq))
                    if method == 'all':
                        decisions = all_pairs(coords, d).astype(int)
                    else:
                        decisions, _ = run(coords, d, .8, SEED + int(target, 36), 'screen_first')
                    elapsed = perf_counter() - start
                    np.testing.assert_array_equal(decisions, labels if method == 'screened' else labels.clip(0))
                    writer.writerow([target, repeat, method, elapsed,
                                     *(int((decisions == v).sum()) for v in (1, -1, 0))])


if __name__ == '__main__':
    benchmark(*map(Path, sys.argv[1:]))
