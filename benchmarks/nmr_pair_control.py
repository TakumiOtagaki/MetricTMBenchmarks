"""Balance an NMR archive comparison by taking the first model pair per deposition."""
import argparse
import csv
import gzip
from pathlib import Path


def first_pairs(source, manifest, output):
    with manifest.open() as f:
        targets = {r['target'] for r in csv.DictReader(f) if r['status'] == 'included'}
    seen = set()
    with gzip.open(source,'rt') as f, gzip.open(output,'xt') as dest:
        rows = csv.DictReader(f)
        w = csv.DictWriter(dest,fieldnames=rows.fieldnames,lineterminator='\n')
        w.writeheader()
        for row in rows:
            if (row['kind'],row['a'],row['b']) != ('native','1','2'):
                continue
            if row['target'] in seen:
                raise ValueError('repeated first pair')
            seen.add(row['target'])
            w.writerow(row)
    if seen != targets:
        raise ValueError('missing depositions')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source','manifest','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    first_pairs(a.source,a.manifest,a.output)
