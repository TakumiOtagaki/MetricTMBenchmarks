"""Check all 11,476 labels for 8VCI from the input mmCIF-derived cache."""
import csv
import gzip
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.full42_cert import run, tasks

work = Path(sys.argv[1]).resolve()
index = list(tasks(work)).index(('8VCI',0,1))
run(work,index)
with gzip.open('results/full42/certified.csv.gz','rt') as ledger:
    expected=[r for r in csv.reader(ledger) if r[0]=='8VCI']
with (work/f'cert/{index}.csv').open() as f:
    assert len(expected)==11476 and list(csv.reader(f))==expected
print("8VCI: every decision and stage matched")
