"""Source-feasible weighted-pose proposals and integer verification on the selected NMR controls."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shlex
from time import perf_counter

import numpy as np
from benchmarks.weight_curvature import Q,kernel,solve
from benchmarks.trimmed_whole_audit import compact_sums


def coordinate_pair(target,a,b):
    base=Path('/tmp/metrictm-consensus-ref/RNA3D_decoys/level1/native')
    manifests=Path('results/extended_study')
    fn='nmr_manifest.csv' if target=='1I3X' else 'nmr_holdout_manifest.csv'
    with (manifests/fn).open() as f:
        sha=next(r['native_sha256'] for r in csv.DictReader(f) if r['target']==target)
    raw=(base/(target+'.cif')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError('source NMR checksum mismatch')
    lines=raw.decode().splitlines()
    start=next(i for i,line in enumerate(lines) if line.startswith('_atom_site.'))
    end=start
    while lines[end].startswith('_atom_site.'):
        end+=1
    names=[line.split('.')[1].strip() for line in lines[start:end]]
    groups={a:{},b:{}}
    for line in lines[end:]:
        if line.lstrip().startswith('#'):
            break
        fields=shlex.split(line)
        if not fields:
            continue
        r=dict(zip(names,fields))
        model=int(r['pdbx_PDB_model_num'])
        if r['label_atom_id']!="C3'" or model not in groups:
            continue
        idx=int(r['label_seq_id'])
        if idx in groups[model]:
            raise ArithmeticError('ambiguous NMR C3-prime')
        scaled=[Fraction(r['Cartn_'+c])*100000 for c in 'xyz']
        if any(t.denominator!=1 for t in scaled):
            raise ValueError('source coordinates not exact on the chosen lattice')
        groups[model][idx]=list(map(int,scaled))
    arc=Path('/tmp/metrictm-nmr42-fine.npz' if target=='1I3X' else '/tmp/metrictm-nmr-holdout.npz')
    with np.load(arc) as z:
        ids=z[target+'_models'];cached=z[target+'_medium']
        result=[]
        for m in (a,b):
            gs=groups[m]
            x=np.asarray([gs[k] for k in range(1,len(gs)+1)],dtype=np.int64)
            np.testing.assert_array_equal(x,cached[np.flatnonzero(ids==m)[0]])
            result.append(x)
    return result


def direct_scores(x,y,d,weights,p):
    weights=list(map(int,weights))
    p=np.array(p,dtype=object)
    W=sum(weights);P=int(p@p)
    if not W or not P or min(weights)<0:
        raise ValueError('invalid weighted pose')
    w=np.array(weights,dtype=object)
    u=W*x-w@x
    v=W*y-w@y
    cross=np.cross(np.broadcast_to(p[1:],u.shape),u)
    u2=P*(u-v)+2*(p[0]*cross+np.cross(np.broadcast_to(p[1:],u.shape),cross))
    norm=(W*P*d)**2
    return [(norm,norm+int(t@t)) for t in u2]


def local(x,y,d,seed,max_starts=32,stop_num=4,stop_den=5):
    x=x.astype(object);y=y.astype(object)
    stat=compact_sums(x,y).astype(object)
    n=len(x)
    best=0
    witness=None
    rng=np.random.default_rng(seed)
    trials=steps=0
    for start in range(max_starts):
        weights=([1]*n if start==0 else np.maximum(1,np.rint(np.exp(rng.normal(0,2,size=n))*1024)).astype(np.int64).tolist())
        trials+=1
        for _ in range(32):
            steps+=1
            K=kernel(stat,weights)[-1]
            eigen,vec=np.linalg.eigh(np.asarray(K,dtype=float))
            q=np.rint(vec[:,-1]*10**8).astype(np.int64).tolist()
            scores=direct_scores(x,y,d,weights,q)
            low=sum(10**12*u//v for u,v in scores)
            if low>best:
                best=low
                witness=[weights,q]
            if stop_den*best>=stop_num*n*10**12:
                return best,witness,trials,steps
            new=[max(1,Q**2*u*u//(v*v)) for u,v in scores]
            if new==weights:
                break
            weights=new
    return best,witness,trials,steps


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('--cap',type=int,default=5000)
    p.add_argument('--starts',type=int,default=32)
    args=p.parse_args()
    with args.input.open() as src,args.out.open('x',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['target','a','b','d_ticks','sites','starts','updates','local_s','cap','covered',
                    'nodes','cover_s','pose_numerator','pose_denominator','qualifies','weights','quaternion'])
        for row in csv.DictReader(src):
            t=row['target'];a,b,d=map(int,(row['a'],row['b'],row['d_ticks']))
            x,y=coordinate_pair(t,a,b)
            begin=perf_counter()
            best,wit,nt,steps=local(x,y,d,169+a*97+b,args.starts)
            ready=perf_counter()
            qualifies=5*best>=4*len(x)*10**12
            nodes=0;covered=False
            if not qualifies:
                hints={}
                covered,nodes,_,_,_=solve(x,y,d,0,row['lo'].split(),row['hi'].split(),int(row['bins']),
                                         args.cap,3,True,hints)
                if hints.get('best_pose',0)>best:
                    wit=[hints['weights'],hints['quaternion']]
            scores=direct_scores(x.astype(object),y.astype(object),d,*wit)
            exact=sum(Fraction(u,v) for u,v in scores)/len(x)
            hit=5*exact>=4
            if hit and covered:
                raise ArithmeticError('exact pose contradicts cover')
            w.writerow([t,a,b,d,len(x),nt,steps,ready-begin,args.cap,int(covered),nodes,perf_counter()-ready,
                        exact.numerator,exact.denominator,int(hit),json.dumps(wit[0]),json.dumps(wit[1])])
            out.flush()


if __name__=='__main__':
    main()
