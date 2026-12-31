"""Test whether the 0.8 predicate depends on the deposited experimental conformer."""
import argparse
import csv
import gzip
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.rigid_pilot import load_cutoff
from benchmarks.certificate_audit import lower_bound,scale_interval,transform
from benchmarks.fractional_certified import features,table
from benchmarks.fractional_matching import full_edges
from benchmarks.fractional_quantized import UNIT, scale_upper
from benchmarks.test_split import rna_scale,fit,sites


def fits(x,y,d):
    L=x.shape[1]
    best=np.full(len(x),-1.)
    pose=np.empty_like(x)
    for lo,hi in [(0,L),(0,max(3,L//2)),(L//3,min(L,L//3+max(3,L//2))),(L-max(3,L//2),L)]:
        w=np.zeros((1,L,1));w[:,lo:hi]=1
        for _ in range(13):
            z=fit(x,y,w)
            v=sites(z,y,d);s=v.mean(axis=1)
            better=s>best
            best[better]=s[better];pose[better]=z[better]
            w=v[:,:,None]**2
    return best,pose


def screen(cache,dest,fixed_scale,first_only=False):
    with np.load(cache) as data,gzip.open(dest,'xt') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow('target kind a b lower_num lower_den upper_num upper_den qx qy qz qw tx ty tz'.split())
        for target in sorted(k[:-7] for k in data.files if k.endswith('_models')):
            ns=data[target+'_models'];native=data[target+'_native'];pred=data[target+'_pred']
            x=np.concatenate((native,pred));grid=data[target+'_grid'];N=len(ns);L=x.shape[1]
            if len(pred) not in (0,30) or len(grid)!=len(x) or not np.array_equal(ns,np.arange(1,N+1)):raise ValueError(target)
            edges=full_edges(L)
            d=rna_scale(L);dlo,dhi=scale_interval(L)
            if fixed_scale is not None:
                d=fixed_scale/10000;dlo=dhi=fixed_scale
            # Edge lengths are translation invariant. Integer origins leave all
            # within-conformer differences unchanged, including their rounding.
            centered=grid-((grid.max(axis=1)+grid.min(axis=1))//2)[:,None,:]
            if np.abs(centered).max()>5_000_000 or dhi>200_000:
                raise ValueError(f"{target} outside certified table domain")
            f=features(centered,edges)
            lut=table(int(f.max()),dhi,8)
            pairs=[(0,1)] if first_only else list(combinations(range(N),2))+list(product(range(N),range(N,len(x))))
            kernel=np.zeros((L,L),np.int64)
            for k in range(0,len(pairs),64):
                a,b=np.array(pairs[k:k+64]).T
                s,z=fits(x[a],x[b],d)
                for h,(i,j) in enumerate(zip(a,b)):
                    rot,tr=transform(x[i],z[h])
                    low,q,t=lower_bound(grid[i],grid[j],rot,tr,dlo)
                    w=lut[abs(f[i]-f[j])//8]
                    kernel[edges[:,0],edges[:,1]]=kernel[edges[:,1],edges[:,0]]=w
                    u,v=linear_sum_assignment(kernel,maximize=True)
                    den=2*L*UNIT;upper=den-int(kernel[u,v].sum(dtype=np.int64))
                    if upper*L*10**6<low*den:raise ValueError('inverted bound')
                    writer.writerow([target,'native' if j<N else 'model',ns[i],ns[j] if j<N else j-N,
                                     low,L*10**6,upper,den,*q,*t])
            out.flush()


def classification(r):
    if 5*int(r['lower_num'])>=4*int(r['lower_den']):return 'A'
    if 5*int(r['upper_num'])<4*int(r['upper_den']):return 'R'
    return 'U'


def cover(cache,source,library,output,nodes,depth,mode,prior,fixed_scale,precise):
    decided=set()
    for path in prior:
        with path.open() as f:
            for r in csv.DictReader(f):
                if int(r.get('rejected',0)) or int(r.get('accepted',0)):decided.add((r['target'],r['kind'],r['a'],r['b']))
    fn=load_cutoff(library)
    with np.load(cache) as data,gzip.open(source,'rt') as f,output.open('x') as dest:
        w=csv.writer(dest,lineterminator='\n');w.writerow('target kind a b rejected rotations translations seconds'.split())
        last=None
        for r in csv.DictReader(f):
            if classification(r)!='U':continue
            target=r['target'];k=target,r['kind'],r['a'],r['b']
            if k in decided:continue
            if target!=last:
                grid=data[target+('_medium' if precise else '_grid')];N=len(data[target+'_models']);L=grid.shape[1]
                units=100000 if precise else 10000
                dhi=fixed_scale*(units//10000) if fixed_scale is not None else scale_upper(L,False,units)
                grid=np.ascontiguousarray(grid-((grid.min(axis=1)+grid.max(axis=1))//2)[:,None,:]);last=target
            i=int(r['a'])-1;j=(int(r['b'])-1) if r['kind']=='native' else N+int(r['b'])
            stats=np.zeros(4,np.int64);start=perf_counter()
            v=fn(grid[i],grid[j],L,dhi,nodes,depth,stats,4,5,mode)
            if v<0:raise ValueError('invalid rigid cover inputs')
            w.writerow([*k,v,*stats[:2],perf_counter()-start]);dest.flush()


def summarize(source,covers,dest):
    decisions={}
    with gzip.open(source,'rt') as f:
        for r in csv.DictReader(f):
            k=r['target'],r['kind'],int(r['a']),int(r['b'])
            if k in decisions:raise ValueError(k)
            decisions[k]=classification(r)
    for file in covers:
        with file.open() as f:
            for r in csv.DictReader(f):
                label='R' if int(r.get('rejected',0)) else ('A' if int(r.get('accepted',0)) else 'U')
                if label=='U':continue
                k=r['target'],r['kind'],int(r['a']),int(r['b'])
                if decisions[k] not in ('U',label):raise ValueError('conflicting certificates')
                decisions[k]=label
    with dest.open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target conformers native_yes native_no native_open model_native_yes model_native_no model_native_open models_certified_all models_certified_none models_certified_sensitive first_native_yes any_native_yes beyond_first_certain remaining_model_status'.split())
        for target in sorted({k[0] for k in decisions}):
            nat=Counter();mods=defaultdict(dict);conformers=set()
            for (t,kind,i,j),label in decisions.items():
                if t!=target:continue
                if kind=='native':
                    nat[label]+=1;conformers.update((i,j))
                else:mods[j][i]=label
            labels=list(mods.values());count=Counter(s for vals in labels for s in vals.values())
            all_yes=sum(set(v.values())=={'A'} for v in labels);all_no=sum(set(v.values())=={'R'} for v in labels)
            sens=sum('A' in v.values() and 'R' in v.values() for v in labels)
            w.writerow([target,len(conformers),*[nat[z] for z in 'ARU'],*[count[z] for z in 'ARU'],
                        all_yes,all_no,sens,sum(v[1]=='A' for v in labels),sum('A' in v.values() for v in labels),
                        sum(v[1]=='R' and 'A' in v.values() for v in labels),len(labels)-all_yes-all_no-sens])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='action',required=True)
    sp=s.add_parser('screen');sp.add_argument('cache',type=Path);sp.add_argument('dest',type=Path)
    sp.add_argument('--scale-grid',type=int)
    sp.add_argument('--first-only',action='store_true',help='Use deposited native models 1 and 2 in each eligible entry.')
    sp=s.add_parser('cover')
    for key in ('cache','source','library','output'):sp.add_argument(key,type=Path)
    sp.add_argument('--nodes',type=int,default=4000);sp.add_argument('--depth',type=int,default=12)
    sp.add_argument('--precise',action='store_true');sp.add_argument('--mode',type=int,default=2,choices=range(5));sp.add_argument('--prior',nargs='*',type=Path,default=[])
    sp.add_argument('--scale-grid',type=int)
    sp=s.add_parser('summary');sp.add_argument('source',type=Path);sp.add_argument('dest',type=Path);sp.add_argument('covers',nargs='*',type=Path)
    a=p.parse_args()
    if getattr(a,'scale_grid',None) is not None and not 1<=a.scale_grid<=200000:p.error('scale in 0.0001-A units must be in [1,200000]')
    if a.action=='screen':screen(a.cache,a.dest,a.scale_grid,a.first_only)
    elif a.action=='cover':cover(a.cache,a.source,a.library,a.output,a.nodes,a.depth,a.mode,a.prior,a.scale_grid,a.precise)
    else:summarize(a.source,a.covers,a.dest)
