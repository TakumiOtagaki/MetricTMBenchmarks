import argparse
from pathlib import Path

import numpy as np

from benchmarks.fractional_pilot import groups
from benchmarks.reference_pose_pilot import reference_trace


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Extract first experimental C3-prime traces, by frozen test42 target')
    for key in ('natives','fasta','output'): p.add_argument(key,type=Path)
    a=p.parse_args(); coords={}
    for target in sorted(groups()):
        seq=''.join((a.fasta/(target+'.fasta')).read_text().splitlines()[1:])
        coords[target]=reference_trace((a.natives/(target+'.cif')).read_bytes(),seq)
        if coords[target] is None: raise ValueError(target)
    np.savez(a.output,**coords)
