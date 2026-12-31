"""Time the same screen and US-align on all fully represented targets of length >=500."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmarks.cif_trace import read_trace
from benchmarks.feedback_length_control import measure


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('coverage','fasta','binary'):
        p.add_argument(a,type=Path)
    p.add_argument('--target')
    args=p.parse_args()
    with (args.coverage/'coordinates.tsv').open() as f:
        groups=defaultdict(list)
        for r in csv.DictReader(f,delimiter='\t'):
            if r['status']=='ok' and int(r['length'])>=500 and r['method']!='native':
                groups[r['target']].append(r)
    if not args.target:
        print('target,L,pairs,pivot_accept,pivot_only,accept,reject,open,screen_cpu_s,screen_peak_KiB,usalign_cpu_s,usalign_peak_KiB,usalign_displayed_hits',flush=True)
        for target in sorted(groups):
            subprocess.run([sys.executable,'-m','benchmarks.feedback_long_rna',args.coverage,args.fasta,args.binary,'--target',target],check=True)
        return
    co=[]
    for r in sorted(groups[args.target],key=lambda r:r['method']):
        seq=''.join((args.fasta/r['level']/'fasta'/(args.target+'.fasta')).read_text().splitlines()[1:])
        _,_,xyz=read_trace((args.coverage/r['member']).read_bytes(),seq)
        if xyz is None:
            raise ValueError('incomplete trace')
        co.append(xyz)
    print(args.target,*measure(np.round(co,3),seq,args.binary),sep=',',flush=True)


if __name__=='__main__':
    main()
