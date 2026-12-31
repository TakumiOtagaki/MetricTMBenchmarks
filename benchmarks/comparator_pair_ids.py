"""Save pair membership so stronger threshold certificates can be joined by identity."""
import argparse
import csv
import gzip
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.fractional_pilot import groups
from benchmarks.search_comparison import qtm_edges, ribo_edges


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','binary','output'): p.add_argument(key,type=Path)
    a=p.parse_args()
    with open('results/comparators/test42.csv') as src:
        reference={(r['target'],r['method']):int(r['candidates']) for r in csv.DictReader(src)}
    with gzip.open(a.output,'xt') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('target i j qTMclust RiboSeek@1 RiboSeek@5 RiboSeek@10'.split())
        for target,models in sorted(groups().items()):
            paths=[a.cache/(r['sha256']+'.cif') for r in models]
            with TemporaryDirectory() as tmp:
                clustered,_=qtm_edges(a.binary,paths,Path(tmp))
            ranked,_,_=ribo_edges(paths,True)
            sets=[clustered,ranked[1],ranked[5],ranked[10]]
            for k,s in zip(('qTMclust','RiboSeek@1','RiboSeek@5','RiboSeek@10'),sets):
                if len(s)!=reference[target,k]:
                    raise ValueError(f'comparator count changed for {target} {k}')
            for i,j in combinations(range(len(paths)),2):
                writer.writerow([target,i,j,*[int((i,j) in s) for s in sets]])


if __name__=='__main__': main()
