"""Positive-certificate stages for the hot-path integer threshold classifier."""
import numpy as np
from numba import njit

from benchmarks.fractional_positive_audit import (
    FINE,GRID,QUAT,UNIT,best_fit,d_lower,fine_witness,fit_rt,lower_num,placed,quantize,
)
from benchmarks.test_split import sites


@njit(cache=True)
def shared_hits(common,ii,jj,d):
    ok=np.zeros(len(ii),dtype=np.bool_)
    denominator=common.shape[1]*UNIT
    for k in range(len(ii)):
        ok[k]=5*lower_num(common[ii[k]],common[jj[k]],d)>=4*denominator
    return ok


@njit(cache=True)
def separate_hits(coarse,ii,jj,quats,translations,d):
    ok=np.zeros(len(ii),dtype=np.bool_)
    denominator=coarse.shape[1]*UNIT
    for k in range(len(ii)):
        z=placed(coarse[ii[k]],quats[k],translations[k])
        ok[k]=5*lower_num(z,coarse[jj[k]],d)>=4*denominator
    return ok


class PoseChecks:
    def __init__(self,fine):
        self.fine=fine

    def prepare(self,coords,coarse,pivot,protein,d):
        self.coords=coords
        self.coarse=coarse
        self.scale=d
        self.dlo=d_lower(coords.shape[1],protein,GRID)
        self.dfine=d_lower(coords.shape[1],protein,FINE)
        self.rot,self.trans,poses=fit_rt(coords,coords[pivot:pivot+1],np.ones((1,coords.shape[1],1)))
        quats,translations=quantize(self.rot,self.trans,GRID,QUAT)
        if np.max(abs(translations))>20000000:
            raise ValueError('unsupported reference translation range')
        self.shared=np.stack([placed(p,q,t) for p,q,t in zip(coarse,quats,translations)])
        return poses

    def fine_passes(self,i,j,rot,trans):
        n,den,_,_=fine_witness(self.fine[i],self.fine[j],rot,trans,self.dfine)
        return 5*n>=4*den

    def reference(self,i,j):
        ok=shared_hits(self.shared,i,j,self.dlo)
        for k in np.flatnonzero(~ok):
            a,b=i[k],j[k]
            r=self.rot[a]@self.rot[b].T
            t=(self.trans[a]-self.trans[b])@self.rot[b].T
            ok[k]=self.fine_passes(a,b,r,t)
        return ok

    def pairwise(self,i,j):
        x,y=self.coords[i],self.coords[j]
        values,rot,trans,calls=best_fit(x,y,self.scale,return_count=True)
        ids=np.flatnonzero(values>=.8)
        hits=np.zeros(len(i),dtype=bool)
        if not len(ids):
            return hits,calls
        quats,moves=quantize(rot[ids],trans[ids],GRID,QUAT)
        if np.max(abs(moves))>20000000:
            raise ValueError('unsupported pair translation range')
        hits[ids]=separate_hits(self.coarse,i[ids],j[ids],quats,moves,self.dlo)
        for h in ids[~hits[ids]]:
            r,t=rot[h],trans[h]
            for step in range(65):
                if self.fine_passes(i[h],j[h],r,t):
                    hits[h]=True
                    break
                if step==64:
                    break
                placing=x[h:h+1]@r+t
                initial=sites(placing,y[h:h+1],self.scale)
                rr,tt,_=fit_rt(x[h:h+1],y[h:h+1],initial[:,:,None]**2)
                r,t=rr[0],tt[0]
        return hits,calls
