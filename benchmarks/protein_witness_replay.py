"""Replay all deposited and predicted protein pair witnesses independently on finer source grids."""
import argparse
import csv
import gzip
from math import isqrt
from pathlib import Path
from time import perf_counter
import numpy as np
from benchmarks.fractional_positive_audit import d_lower,FINE
from benchmarks.external_protein_graph import CUTS

UNIT=10**12

def matrix(q):
    v=np.asarray(q[:3],dtype=object);w=q[3];n=int(v@v+w*w)
    x,y,z=v
    # Row-vector rotation from scalar, axis cross product and projection.
    skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]],dtype=object)
    return n,(w*w-int(v@v))*np.eye(3,dtype=object)+2*np.outer(v,v)+2*w*skew

def run(src,dest):
    with (dest/'witness_replay.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('pool geometry_pairs source_rows fine_lower_below_original extra_cutoff_positives seconds'.split())
        for path in sorted(src.glob('*.npz')):
            tick=perf_counter();z=np.load(path);fine=z['fine'].astype(object);classes=z['geometry_class']
            if z['coords'].shape!=fine.shape:raise ValueError('coordinate grid shape mismatch')
            # A repeated file in these pools actually carries identical source decimals.
            for c in set(classes):
                idx=np.flatnonzero(classes==c)
                if len(idx)>1 and any(not np.array_equal(z['decimals'][idx[0]],z['decimals'][j]) for j in idx[1:]):
                    raise ValueError('copy differs in coordinate frame')
            L=fine.shape[1];d=d_lower(L,True,FINE);den=L*UNIT
            num_pairs=0;source_rows=0;lowered=0;new=0
            with gzip.open(dest/(path.stem+'.brackets.csv.gz'),'rt') as g:
                for row in csv.DictReader(g):
                    i,j=int(row['i']),int(row['j']);cells=int(row['cells'])
                    q=[int(row[k]) for k in ('qx','qy','qz','qw')]
                    t=np.array([int(row[k])*(FINE//cells) for k in ('tx','ty','tz')],dtype=object)
                    n,m=matrix(q);res=fine[i]@m+(t-fine[j])*n
                    sq=np.sum(res*res,axis=1);num=0
                    for v in sq:
                        r=isqrt(int(v))//n+3;num+=UNIT*d*d//(d*d+r*r)
                    prev,pden=int(row['lower_num']),int(row['lower_den'])
                    if num*pden<prev*den:lowered+=1
                    for tau in CUTS:
                        if prev*100>=tau*pden and num*100<tau*den:raise ArithmeticError('lost a source-certified positive')
                        if prev*100<tau*pden and num*100>=tau*den:new+=int(row['multiplicity'])
                    num_pairs+=1;source_rows+=int(row['multiplicity'])
            w.writerow([path.stem,num_pairs,source_rows,lowered,new,perf_counter()-tick]);f.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();run(a.source,a.dest)
