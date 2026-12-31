"""Certify selected possible-clique edges, replaying original finite decimal coordinates."""
import argparse
import csv
import ctypes
import gzip
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.md_common_quartet import matrix
from benchmarks.md_r2454_poses import search
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.test_split import SEED

SCORE=10**12


def radius_score(x,ux,y,uy,rot,trans):
    q=tuple(map(int,np.rint(Rotation.from_matrix(rot).as_quat()*10**10)))
    t=tuple(map(int,np.rint(trans*10**8)))
    norm,mat=matrix(q)
    ux,uy=int(ux),int(uy)
    den=ux*uy*norm*10**8
    diff=(x@mat)*uy*10**8-y*(ux*norm*10**8)+np.array(t,dtype=object)*(ux*uy*norm)
    f=9*den**2
    num=sum(SCORE*f//(f+25*int(s)) for s in (diff*diff).sum(axis=1))
    return num,len(x)*SCORE,q,t


def grid(x,ux,rotation,unit):
    q=tuple(map(int,np.rint(Rotation.from_matrix(rotation).as_quat()*10**10)))
    norm,r=matrix(q)
    num=((len(x)*x-x.sum(axis=0))@r)*unit
    den=len(x)*int(ux)*norm
    p,rem=num//den,num%den
    return np.ascontiguousarray(p+(2*rem>den)+((2*rem==den)&(p%2==1)),dtype=np.int64),q


class Certifier:
    def __init__(self,source,lib):
        with np.load(source) as z:
            self.ids=z['model_id']
            self.by_id={int(v):i for i,v in enumerate(self.ids)}
            self.raw=z['raw_decimal'].astype(object)
            self.unit=z['raw_unit']
            self.coords=z['raw_decimal']/self.unit[:,None,None]
        fn=ctypes.CDLL(str(lib.resolve())).rigid_reject_weighted_at
        ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        fn.argtypes=[ptr,ptr,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,
                     ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ptr,ctypes.c_int64]
        fn.restype=ctypes.c_int
        self.fn=fn
        self.interior=Rotation.from_quat([3,5,7,19]).as_matrix()
        self.bases={}
        triples=list(combinations(range(22),3))
        init=np.zeros((len(triples)+1,22))
        init[np.arange(len(triples))[:,None],np.array(triples)]=1
        init[-1]=1
        self.initial=init

    def one(self,idx,jdx,cap,depth,strong=True,cutoff=(4,5)):
        numerator,denominator=cutoff
        if not 0<numerator<denominator<=10**6:
            raise ValueError('Expected a threshold in (0,1) with denominator at most one million')
        i,j=self.by_id[idx],self.by_id[jdx]
        xf,yf=self.coords[i],self.coords[j]
        x,y=self.raw[i],self.raw[j]
        ux,uy=int(self.unit[i]),int(self.unit[j])
        weights=np.ones((1,22))
        for k in range(64):
            r,t=poses(xf,yf,weights)
            sq=np.square((xf@r[0]+t[0]-yf)/.6).sum(axis=1)
            updated=(1+sq[None])**-2
            if np.max(abs(weights-updated))<1e-12:
                weights=updated;break
            weights=updated
        rot,trans=r[0],t[0]
        score=float((1/(1+sq)).mean())
        if strong:
            rng=np.random.default_rng([SEED,idx,jdx])
            found,new_r,new_t=search(xf,yf,self.initial,rng.choice(len(self.initial)-1,24,replace=False))
            if found>score:
                score,rot,trans=found,new_r,new_t
                weights=(1+np.square((xf@rot+trans-yf)/.6).sum(axis=1)[None])**-2
        num,den,q,t=radius_score(x,ux,y,uy,rot,trans)
        blank=(0,'','','',0,0,0,0.)
        if denominator*num>=numerator*den:
            return (1,num,den,' '.join(map(str,q)),' '.join(map(str,t)),*blank)
        if j not in self.bases:
            _,_,axes=np.linalg.svd(yf-yf.mean(axis=0),full_matrices=False)
            basis=axes.T.copy()
            if np.linalg.det(basis)<0:basis[:,-1]*=-1
            self.bases[j]=basis,{}
        basis,cache=self.bases[j]
        for units in (400000,300000,200000):
            a,qa=grid(x,ux,rot@basis@self.interior,units)
            if units not in cache:cache[units]=grid(y,uy,basis,units)
            b,qb=cache[units]
            if max(np.abs(a).max(),np.abs(b).max())<=10**7:break
        else:raise ValueError('Source outside cover grid')
        w=np.ascontiguousarray(np.rint(1024*weights[0]),dtype=np.int64)
        least=min(2**62,weighted_floor(a,b,w))
        stats=np.zeros(4,dtype=np.int64)
        tick=perf_counter()
        reject=self.fn(a,b,22,3*units//5,cap,depth,stats,numerator,denominator,4,w,least)
        if reject not in (0,1):raise ArithmeticError('Rigid range error')
        return (-int(reject),num,den,' '.join(map(str,q)),' '.join(map(str,t)),
                units,' '.join(map(str,qa)),' '.join(map(str,qb)),' '.join(map(str,w.tolist())),
                least,int(stats[0]),int(stats[1]),perf_counter()-tick)


HEADER=('archive_i','archive_j','certified','lower_num','lower_den','pose_q','pose_t_1e8',
        'units_per_A','cover_qx','cover_qy','weights','weighted_sse_floor','rotations','translations','kernel_s',
        'node_limit','translation_depth')


def run(source,library,manifest,output,nodes,depth,maximum,strong):
    engine=Certifier(source,library)
    with manifest.open() as f:
        rows=[r for r in csv.DictReader(f) if not int(r.get('certified',0))]
    if maximum:rows=rows[:maximum]
    opener=gzip.open if output.suffix=='.gz' else open
    with opener(output,'wt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(HEADER)
        for row in rows:
            i,j=sorted((int(row['archive_i']),int(row['archive_j'])))
            w.writerow((i,j,*engine.one(i,j,nodes,depth,strong),nodes,depth));f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','library','manifest','output'):p.add_argument(n,type=Path)
    p.add_argument('--nodes',type=int,default=12000);p.add_argument('--depth',type=int,default=23)
    p.add_argument('--maximum',type=int);p.add_argument('--single-start',action='store_true')
    a=p.parse_args()
    run(a.source,a.library,a.manifest,a.output,a.nodes,a.depth,a.maximum,not a.single_start)
