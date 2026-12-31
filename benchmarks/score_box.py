"""Python binding for score-variable exclusion on original-coordinate enclosures."""
import ctypes
from pathlib import Path

import numpy as np


class ScoreBoxes:
    def __init__(self, path):
        self.dll=ctypes.CDLL(str(Path(path).resolve()))
        self.call=self.dll.weight_general
        ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        self.call.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int64,ctypes.c_int,ctypes.c_int64,ptr]
        self.call.restype=ctypes.c_int

    def exclude(self,x,y,scale_ticks,nodes,exact=False):
        if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or x.dtype!=np.int64 or y.dtype!=np.int64:
            raise ValueError('expected two integer coordinate arrays of shape (L,3)')
        if not 1<=len(x)<=64 or nodes<1:
            raise ValueError('unsupported length or node budget')
        stats=np.zeros(6,dtype=np.int64)
        answer=self.call(np.ascontiguousarray(x),np.ascontiguousarray(y),len(x),scale_ticks,
                         int(not exact),nodes,stats)
        if answer not in (0,1):
            raise ValueError('input outside supported integer domain')
        return bool(answer),stats


def screen_states(arrays,states,ii,jj,library,protein,nodes,max_sites):
    from benchmarks.fractional_quantized import scale_upper
    grid=arrays['coarse'];L=grid.shape[1]
    excluded=np.zeros(len(states),bool)
    calls=visited=0
    if L<=max_sites:
        d=scale_upper(L,protein,10000)
        for k in np.flatnonzero(states==0):
            ok,stats=library.exclude(grid[ii[k]],grid[jj[k]],d,nodes)
            calls+=1;visited+=int(stats[0]);excluded[k]=ok
    return excluded,calls,visited
