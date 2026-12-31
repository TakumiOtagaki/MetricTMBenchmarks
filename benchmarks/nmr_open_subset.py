"""Extract original NMR pair records still open after specified certificate tables."""
import argparse
import csv
import gzip
from pathlib import Path

from benchmarks.nmr_archive_summary import read_graph, read_records


def key(row):
    return row['target'],row['kind'],int(row['a']),int(row['b'])


def subset(args):
    labels=read_graph(args.source,args.updates)
    eligible={k for k,label in labels.items() if label=='U'}
    if args.examined:
        eligible.intersection_update(key(row) for row in read_records(args.examined))
    with gzip.open(args.source,'rt') as source, gzip.open(args.output,'xt') as dest:
        rows=csv.DictReader(source)
        out=csv.DictWriter(dest,rows.fieldnames,lineterminator='\n')
        out.writeheader()
        for row in rows:
            if key(row) in eligible:
                out.writerow(row)
    if args.cover_input:
        with args.cover_input.open('x') as dest:
            out=csv.writer(dest,lineterminator='\n')
            out.writerow(['target','kind','a','b','rejected'])
            out.writerows((*pair,0) for pair in sorted(eligible))
    print(len(eligible))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--updates',type=Path,nargs='+',required=True)
    p.add_argument('--examined',type=Path,help='Restrict to pairs already attempted in this pass')
    p.add_argument('--cover-input',type=Path,help='Also write input IDs for a fine pose-space cover')
    subset(p.parse_args())
