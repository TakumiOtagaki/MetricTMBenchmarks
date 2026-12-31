"""Repeat difficult absolute cutoffs after excluding cells without a stationary pose."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.casp16_relative import load_relative
from benchmarks.md_r2454_rigid_replay import enclosure
from benchmarks.rigid_quadratic import weighted_floor


def run(a):
    fn=load_relative(a.library)
    with np.load(a.source) as z:ids=list(z['model_id']);raw=z['raw_decimal'].astype(object);units=z['raw_unit']
    with a.cases.open() as f:rows=[r for r in csv.DictReader(f) if not int(r['certified'])]
    with a.out.open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('archive_i archive_j certified units_per_A weighted_sse_floor node_limit translation_depth rotations translations comparative deepest seconds'.split())
        for row in rows:
            ix,jx=ids.index(int(row['archive_i'])),ids.index(int(row['archive_j']))
            for ticks in [650000,550000,400000]:
                x=enclosure(raw[ix],units[ix],list(map(int,row['cover_qx'].split())),ticks)
                y=enclosure(raw[jx],units[jx],list(map(int,row['cover_qy'].split())),ticks)
                if max(abs(x).max(),abs(y).max())>10**7:continue
                wt=np.array(list(map(int,row['weights'].split())),np.int64)
                sse=min(2**62,weighted_floor(x,y,wt));stats=np.zeros(4,np.int64)
                tick=process_time()
                status=fn(x,y,np.zeros_like(x),22,3*ticks//5,3*ticks//5,a.nodes,a.depth,stats,4,5,wt,sse)
                if status not in (0,1) or stats[2]:raise ArithmeticError('absolute stationary cover failure')
                w.writerow((ids[ix],ids[jx],-status,ticks,sse,a.nodes,a.depth,*stats,process_time()-tick));f.flush()
                if status:break


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','library','cases','out'):p.add_argument(k,type=Path)
    p.add_argument('--depth',type=int,default=25);p.add_argument('--nodes',type=int,default=200000)
    a=p.parse_args();run(a)
