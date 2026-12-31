"""Collect pairs still lacking a decision after one or more certified cover passes."""
import argparse
import csv
from pathlib import Path

from benchmarks.extension_summary import identity, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roster', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('covers', nargs='+', type=Path)
    a = p.parse_args()
    open_pairs = {key for key, (label, _) in load(a.covers).items() if label == 'U'}
    with a.roster.open() as src:
        reader = csv.DictReader(src)
        fields = reader.fieldnames
        rows = [r for r in reader if identity(r) in open_pairs]
    if len(rows) != len(open_pairs) or {identity(r) for r in rows} != open_pairs:
        raise ValueError('missing or repeated open pair')
    with a.output.open('x') as dest:
        out = csv.DictWriter(dest, fields, lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    print(f'{len(rows)} open pairs')


if __name__ == '__main__':
    main()
