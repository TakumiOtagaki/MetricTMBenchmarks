"""Find closest-pair contenders among the 98 deposited AdK-DIMS frames."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks.adk_threshold_graph import load
from benchmarks.closest_pool import run
from benchmarks.fractional_positive_audit import FINE


def closest_adk(source, output):
    x,coarse=load(source)
    ids=[f'frame_{k}' for k in range(len(x))]
    with TemporaryDirectory() as folder:
        root=Path(folder)
        pool,grid,roster=root/'pool.npz',root/'grid.npz',root/'roster.csv'
        np.savez(pool,names=np.asarray(ids),coords=x)
        # The source DCD reader returns float32. Its product with 10^6 fits
        # in the float64 significand, so both quantizations round the source.
        np.savez(grid,coarse=coarse,fine=np.rint(x*FINE).astype(np.int64))
        with roster.open('w') as stream:
            writer=csv.writer(stream)
            writer.writerow(['local_index','cache_index','archive_identifier'])
            writer.writerows((k,k,name) for k,name in enumerate(ids))
        run(SimpleNamespace(pool=pool,grid=grid,roster=roster,out=output,starts=32,protein=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    closest_adk(args.source,args.output)
