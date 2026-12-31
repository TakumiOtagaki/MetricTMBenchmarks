"""Prepare length-specific kernels and apply rotation-conditioned two-site checks."""
import argparse
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist,squareform

from benchmarks.fractional_quantized import scale_upper
from metrictm import two_point_penalty


def prepare(manifest,destination):
    src=Path(__file__).with_name('md_rotation_edges.cpp')
    destination.mkdir(parents=True,exist_ok=False)
    with manifest.open() as f:
        keys={(int(r['sites']),r['molecule']=='protein') for r in csv.DictReader(f)}
    entries={}
    for length,protein in sorted(keys):
        scale=scale_upper(length,protein,10000)
        if not (2<=length<=256 and 8<=scale<=100000):continue
        tag=f'{length}_{scale}'
        path=destination/(tag+'.so')
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',f'-DMT_ROT_EDGE_LENGTH={length}',
                        f'-DMT_ROT_EDGE_SCALE={scale}',str(src),'-o',str(path)],check=True)
        entries[tag]=hashlib.sha256(path.read_bytes()).hexdigest()
    (destination/'manifest.json').write_text(json.dumps(entries,indent=2)+'\n')


def screen(grid,ii,jj,states,protein,folder,nodes,depth,boxes,progress=None):
    length=grid.shape[1]
    scale=scale_upper(length,protein,10000)
    tag=f'{length}_{scale}'
    manifest=json.loads((folder/'manifest.json').read_text())
    if tag not in manifest:
        return [],0,0
    binary=folder/(tag+'.so')
    if hashlib.sha256(binary.read_bytes()).hexdigest()!=manifest[tag]:
        raise ValueError('rotation-kernel hash mismatch')
    dll=ctypes.CDLL(str(binary.resolve()))
    if dll.md_rotation_length()!=length or dll.md_rotation_scale()!=scale:
        raise ValueError('rotation-kernel shape mismatch')
    fn=dll.md_rotation_edges
    i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    i32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    fn.argtypes=[i64,i64,i32,ctypes.c_int,ctypes.c_int,ctypes.c_int,i64]
    fn.restype=ctypes.c_int
    coords=np.ascontiguousarray(grid-((grid.min(axis=1)+grid.max(axis=1))//2)[:,None])
    if np.abs(coords).max()>5000000:return [],0,0
    lengths=np.stack([squareform(pdist(x)) for x in coords])
    removed=[];visits=0
    todo=np.flatnonzero(states==0)
    for k in todo:
        i,j=ii[k],jj[k]
        weights=two_point_penalty(np.abs(lengths[i]-lengths[j])/scale)
        _,perm=linear_sum_assignment(weights,maximize=True)
        stats=np.zeros(5,np.int64)
        flag=fn(coords[i],coords[j],np.ascontiguousarray(perm,dtype=np.int32),nodes,depth,boxes,stats)
        if flag not in (0,1):raise ArithmeticError('invalid rotation cover call')
        if flag:removed.append(k)
        visits+=int(stats[0])
        if progress is not None and flag:
            progress('rotated_edges', 0, 1)
    return removed,len(todo),visits


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('destination',type=Path)
    a=parser.parse_args()
    prepare(a.manifest,a.destination)
