"""Produce the input roster for a more expensive rigid search, with exact identity checks."""
import argparse
import csv
from pathlib import Path


def key(row):
    return row['target'],int(row['i']),int(row['j'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roster',type=Path);p.add_argument('decisions',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    with a.roster.open() as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    with a.decisions.open() as f: seen=list(csv.DictReader(f))
    ids={key(r):int(r['rejected']) for r in seen}
    if len(ids)!=len(seen) or len(rows)!=len(ids) or set(ids)!={key(r) for r in rows}:
        raise ValueError('incomplete, duplicate or different pair roster')
    with a.output.open('x') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader()
        for r in rows:
            if not ids[key(r)]: w.writerow(r)


if __name__=='__main__': main()
