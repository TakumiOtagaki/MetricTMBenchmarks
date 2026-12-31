"""Bracket six TM-score cutoffs on independently deposited protein conformers and predictions."""
import argparse
import csv
import gzip
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from benchmarks.casp16_relative import load_relative
from benchmarks.closest_full_protein import compare
from benchmarks.fractional_certified import features, table
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_positive_audit import QUAT, d_lower, fit_rt, lower_num, placed, quantize, fine_witness
from benchmarks.fractional_quantized import GRID, UNIT, scale_upper
from benchmarks.rigid_quadratic import weighted_floor
from benchmarks.stationary_cover import rotate_grid,source_lattice

CUTS=(70,75,80,85,90,95)


def groups_for(z):
    ids=z['geometry_class']
    return [np.flatnonzero(ids==k) for k in range(max(ids)+1)]


def intervals(z, dest, cutoffs=CUTS):
    start=perf_counter(); groups=groups_for(z)
    use=np.array([g[0] for g in groups])
    x=z['coords'][use];coarse=z['coarse'][use];fine=z['fine'][use]
    n,L=x.shape[:2];d=max(.5,1.24*np.cbrt(L-15)-1.8)
    low,high=d_lower(L,True,GRID),scale_upper(L,True,GRID)
    edges=full_edges(L);f=features(coarse,edges)
    lookup=table(int(f.max()),high,8)
    matrix=np.zeros((L,L),np.int64);left,right=edges.T
    ii,jj=np.triu_indices(n,1);prep=perf_counter()-start
    pose_seconds=0.;edge_seconds=0.;dense=0
    with gzip.open(dest,'xt') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow('i j multiplicity lower_num lower_den upper_num upper_den cells qx qy qz qw tx ty tz'.split())
        for off in range(0,len(ii),128):
            k=slice(off,off+128);i,j=ii[k],jj[k]
            tick=perf_counter()
            a,b=x[i],x[j]
            r,t,p=fit_rt(a,b,np.ones((1,L,1)))
            for _ in range(14):
                s=1/(1+np.sum((p-b)**2,axis=-1)/d**2)
                r,t,p=fit_rt(a,b,(s*s)[:,:,None])
            q,tr=quantize(r,t,GRID,QUAT)
            pose_seconds+=perf_counter()-tick
            for h,(u,v) in enumerate(zip(i,j)):
                tick=perf_counter()
                num=int(lower_num(placed(coarse[u],q[h],tr[h]),coarse[v],low));den=L*UNIT
                score=float(np.mean(1/(1+np.sum((p[h]-b[h])**2,axis=-1)/d**2)))
                quat,trans,cells=q[h],tr[h],GRID
                if any(num*100<k*den and k/100<=score+1e-9 for k in cutoffs):
                    num,den,quat,trans=fine_witness(fine[u],fine[v],r[h],t[h],d_lower(L,True,10**6));cells=10**6
                pose_seconds+=perf_counter()-tick
                upper=Fraction(1)
                if num*100<max(cutoffs)*den:
                    tick=perf_counter();dense+=1
                    matrix[left,right]=matrix[right,left]=lookup[np.abs(f[u]-f[v])//8]
                    rr,cc=linear_sum_assignment(matrix,maximize=True)
                    upper=1-Fraction(int(matrix[rr,cc].sum()),2*L*UNIT)
                    edge_seconds+=perf_counter()-tick
                assert Fraction(num,den)<=upper
                w.writerow([use[u],use[v],len(groups[u])*len(groups[v]),num,den,upper.numerator,upper.denominator,cells,*quat,*trans])
    return [n,L,len(ii),dense,prep,pose_seconds,edge_seconds,perf_counter()-start]


def bracket(path):
    with gzip.open(path,'rt') as f:return list(csv.DictReader(f))


class PairCover:
    def __init__(self,z,library,scales=(10000,25000,50000,100000)):
        self.fn=load_relative(library);self.x=z['coords'];L=self.x.shape[1]
        self.centered,self.lattice=source_lattice(z['decimals'])
        self.scale=max(u for u in scales if scale_upper(L,True,u)<=10**6 and
                       u*np.max(np.linalg.norm(self.x-self.x.mean(axis=1,keepdims=True),axis=2))<9999998)
        self.low=d_lower(L,True,self.scale);self.high=scale_upper(L,True,self.scale)
        self.d=(self.low+self.high)/(2*self.scale)
        self.axes=[];self.ys=[];self.diff=np.zeros((L,3),np.int64)
        self.orient=Rotation.from_quat([3,5,7,19]).as_matrix()
        for i,a in enumerate(self.x):
            _,_,vt=np.linalg.svd(a-a.mean(axis=0),full_matrices=False)
            r=vt.T.copy()
            if np.linalg.det(r)<0:r[:,-1]*=-1
            self.axes.append(r);self.ys.append(rotate_grid(self.centered[i],self.lattice,r,self.scale))
    def prepare(self,i,j):
        a,b=self.x[i:i+1],self.x[j:j+1]
        r,t,p=fit_rt(a,b,np.ones((1,a.shape[1],1)))
        for _ in range(12):
            s=1/(1+np.sum((p-b)**2,axis=-1)/self.d**2)
            r,t,p=fit_rt(a,b,(s*s)[:,:,None])
        w=np.rint(1024*s[0]**2).astype(np.int64)
        gx=rotate_grid(self.centered[i],self.lattice,r[0]@self.axes[j]@self.orient,self.scale)
        gy=self.ys[j]
        return gx,gy,w,min(2**62,weighted_floor(gx,gy,w))
    def query(self,prepared,cut,nodes,depth):
        x,y,w,E=prepared;stats=np.zeros(4,np.int64)
        flag=self.fn(x,y,self.diff,len(x),self.low,self.high,nodes,depth,stats,cut.numerator,cut.denominator,w,E)
        if flag not in (0,1) or stats[2]!=0:raise ValueError('source or cutoff outside cover domain')
        return flag,stats


def cover(z, bracket_path, dest, library, nodes, depth, previous):
    rows=bracket(bracket_path);solver=PairCover(z,library)
    proven={}
    if previous:
        for prior in previous:
            with gzip.open(prior,'rt') as f:
                for row in csv.DictReader(f):
                    if row['excluded']=='1':
                        pair=(int(row['i']),int(row['j']))
                        proven[pair]=min(proven.get(pair,101),int(row['cutoff']))
    with gzip.open(dest,'xt') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('i j cutoff excluded nodes translations depth seconds work_limit translation_depth'.split())
        for row in rows:
            i,j=int(row['i']),int(row['j'])
            lo=Fraction(int(row['lower_num']),int(row['lower_den']));hi=Fraction(int(row['upper_num']),int(row['upper_den']))
            cuts=[k for k in CUTS if lo<Fraction(k,100)<=hi and k<proven.get((i,j),101)]
            if not cuts:continue
            t0=perf_counter();prepared=solver.prepare(i,j)
            # The easiest (highest) unresolved cutoff is tried first.
            for k in reversed(cuts):
                status,stats=solver.query(prepared,Fraction(k,100),nodes,depth)
                w.writerow([i,j,k,status,*stats[[0,1,3]],perf_counter()-t0,nodes,depth]);t0=perf_counter()
                if status==0:break
            f.flush()


def rank_cover(z,base,library,nodes,depth):
    with base.with_suffix('.pairs.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['metric']=='TM' and r['possible_optimum']=='1']
    best=max(rows,key=lambda r:Fraction(int(r['lower_num']),int(r['lower_den'])))
    lo=Fraction(int(best['lower_num']),int(best['lower_den']))
    cut=Fraction(10**6*lo.numerator//lo.denominator,10**6)
    solver=PairCover(z,library)
    with base.with_suffix(f'.rank{nodes}.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('winner_i winner_j i j cutoff_num cutoff_den excluded rotations translations depth seconds budget translation_depth'.split())
        for r in rows:
            if r==best:continue
            tick=perf_counter();i,j=int(r['i']),int(r['j'])
            excluded,stats=solver.query(solver.prepare(i,j),cut,nodes,depth)
            w.writerow([best['i'],best['j'],i,j,cut.numerator,cut.denominator,excluded,*stats[[0,1,3]],perf_counter()-tick,nodes,depth]);f.flush()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['rank','intervals','cover','rank-cover','final-pair']);p.add_argument('cache',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--library',type=Path);p.add_argument('--nodes',type=int,default=1000);p.add_argument('--depth',type=int,default=16)
    p.add_argument('--previous',nargs='*',type=Path)
    p.add_argument('--pair',nargs=2,type=int,metavar=('I','J'))
    p.add_argument('--percent',type=int,default=95)
    p.add_argument('--scales',nargs='+',type=int,default=[100000,200000,250000,300000,330000])
    a=p.parse_args();z=np.load(a.cache);base=a.dest/a.cache.stem
    if a.action=='rank':
        compare(z['names'],z['coords'],z['coarse'],z['fine'],groups_for(z),base)
    elif a.action=='final-pair':
        if a.pair is None or not 0<a.percent<=100:p.error('final-pair requires --pair I J and a cutoff in (0,100]')
        i,j=a.pair
        solver=PairCover(z,a.library,tuple(a.scales))
        flag,stats=solver.query(solver.prepare(i,j),Fraction(a.percent,100),a.nodes,a.depth)
        with base.with_suffix('.final.csv').open('x') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow('i j cutoff units excluded rotations translations depth budget translation_depth'.split())
            w.writerow([i,j,a.percent,solver.scale,flag,*stats[[0,1,3]],a.nodes,a.depth])
    elif a.action=='rank-cover':rank_cover(z,base,a.library,a.nodes,a.depth)
    elif a.action=='intervals':
        info=intervals(z,base.with_suffix('.brackets.csv.gz'))
        with base.with_suffix('.times.csv').open('x') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow('geometries sites geometry_pairs assignments prep_seconds pose_seconds assignment_seconds total_seconds'.split());w.writerow(info)
    else:
        cover(z,base.with_suffix('.brackets.csv.gz'),base.with_suffix(f'.cover{a.nodes}.csv.gz'),a.library,a.nodes,a.depth,a.previous)

if __name__=='__main__':main()
