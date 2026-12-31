"""Check both new RK searches against each archived pair, including open status."""
import csv
import gzip
from pathlib import Path
import sys
import numpy as np

work = Path(sys.argv[1])
with gzip.open('results/full42-bench/pairs.csv.gz','rt') as f:
    predictions = {}
    for r in csv.DictReader(f):
        predictions.setdefault(r['target'],[]).append(tuple(int(r[k]) for k in ['i','j','direct','screen']))
assert len(predictions)==42
for t,expected in predictions.items():
    with np.load(work/(t+'.rk.npz')) as z:
        actual = np.column_stack([*np.triu_indices(152,1),z['direct'],z['screen']])
        np.testing.assert_array_equal(actual,expected)
print("Matched every direct and screened RK label for 481,992 RNA pairs.")
