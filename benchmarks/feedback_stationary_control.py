"""Replay the three stationarity policies from identical archived integer kernel inputs."""
import argparse
import csv
import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def run(inputs, out):
    kernel=Path(__file__).with_name('rigid_search')/'relative.cpp'
    variants={'neither':(0,0),'translation':(1,0),'both':(1,1)}
    with tempfile.TemporaryDirectory() as tmp, np.load(inputs) as pool:
        for name,(shift,rotation) in variants.items():
            lib=Path(tmp)/(name+'.so')
            subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC','-DMETRICTM_ROTATION_DEPTH=21',
                            f'-DMETRICTM_STATIONARY={shift}',f'-DMETRICTM_STATIONARY_ROTATION={rotation}',
                            kernel,'-o',lib],check=True)
            fn=ctypes.CDLL(str(lib)).rigid_rank_relative
            ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
            integer=ctypes.c_int64
            fn.argtypes=[ptr,ptr,ptr,integer,integer,integer,integer,ctypes.c_int,ptr,integer,integer,ptr,integer]
            fn.restype=ctypes.c_int
            with (out/f'stationary-{name}.csv').open('w') as f:
                writer=csv.writer(f, lineterminator='\n')
                writer.writerow(('i','j','archive_i','archive_j','excluded','rotation_nodes','translation_nodes'))
                for k,ids in enumerate(pool['ids']):
                    x,y=pool['x'][k],pool['y'][k]
                    stats=np.zeros(4,dtype=np.int64)
                    flag=fn(x,y,np.zeros_like(x),len(x),pool['dlo'][k],pool['dhi'][k],8000,19,
                            stats,4,5,pool['weights'][k],pool['floor'][k])
                    if flag not in (0,1) or stats[2]!=0:
                        raise ArithmeticError('invalid absolute-cutoff result')
                    writer.writerow([*ids,flag,*stats[:2]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();args.out.mkdir(exist_ok=True)
    run(args.inputs,args.out)
