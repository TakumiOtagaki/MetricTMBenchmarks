"""Paired timings for certified enumeration and exhaustive fits on identical GCAA subpools."""
import argparse
import csv
import hashlib
import re
import resource
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter,process_time
from types import SimpleNamespace

import numpy as np

from benchmarks.gcaa_complete import run
from benchmarks.test_split import fit,refinement,sites


def cpu():
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+child.ru_utime+child.ru_stime


def usalign(binary,raw,ids,folder):
    seq='GCGCAAGC'
    listing=folder/'list'
    names=[f'f{i}.pdb' for i in range(len(ids))]
    listing.write_text('\n'.join(names)+'\n')
    for name,model in zip(names,raw[ids]):
        with (folder/name).open('w') as f:
            for pos,(res,xyz) in enumerate(zip(seq,model),1):
                x,y,z=xyz/1000
                f.write(f"ATOM  {pos:5d}  C3' {res:>3} A{pos:4d}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
            f.write('END\n')
    cmd=[str(binary),'-dir',str(folder.resolve())+'/',str(listing),'-mol','RNA','-TMscore','1','-outfmt','2']
    seen=np.zeros((len(ids),len(ids)),bool)
    positive=set()
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as p:
        for line in p.stdout:
            if line.startswith('#') or not line.strip():continue
            a,b,s1,s2,_,_,_,_,n,m,k=line.split()
            if s1!=s2 or [int(n),int(m),int(k)]!=[8]*3:raise ValueError('wrong correspondence')
            i,j=[int(re.search(r'f(\d+)\.pdb',v).group(1)) for v in (a,b)]
            if not 0<=i<j<len(ids) or seen[i,j]:raise ValueError('pair ID')
            seen[i,j]=True
            if float(s1)>=.8:positive.add((ids[i],ids[j]))
        if p.wait():raise RuntimeError('US-align failed')
    if seen.sum()!=len(ids)*(len(ids)-1)//2:raise ValueError('incomplete US-align run')
    return positive


def kabsch(raw,ids):
    x=raw[ids].astype(float)/1000
    i,j=np.triu_indices(len(ids),1)
    hits=set()
    for idx in range(0,len(i),512):
        a,b=i[idx:idx+512],j[idx:idx+512]
        init=sites(fit(x[a],x[b],np.ones((1,8,1))),x[b],.3)
        mask=refinement(x[a],x[b],.3,init)>=.8
        hits.update(zip(ids[a[mask]],ids[b[mask]]))
    return hits


def study(a):
    with np.load(a.source) as z:raw=z['xyz_milli']
    a.out.mkdir(exist_ok=False,parents=True)
    with (a.out/'timings.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed subset frames pairs repeat method hits wall_s cpu_s roster_sha256 hits_sha256'.split())
        for n in a.sizes:
            rng=np.random.default_rng(a.seed)
            group='random'
            if a.include_endpoints:
                with a.include_endpoints.open() as file:
                    rows=list(csv.DictReader(file))
                chosen=np.unique([int(r[k]) for r in rows for k in ('frame1','frame2')])
                if n<len(chosen):raise ValueError('pool smaller than the fixed endpoints')
                other=np.setdiff1d(np.arange(len(raw)),chosen)
                ids=np.sort(np.concatenate((chosen,rng.choice(other,n-len(chosen),False))))
                group='positive_endpoints_plus_random'
            else:
                ids=np.sort(rng.choice(len(raw),n,False))
            roster=a.out/f'{group}{n}.txt'
            np.savetxt(roster,ids,fmt='%i')
            roster_hash=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
            all_hits={}
            for rep in range(a.repeats):
                order=['exact','US-align','Kabsch']
                order=order[rep%3:]+order[:rep%3]
                for name in order:
                    with TemporaryDirectory() as tmp:
                        job=Path(tmp)
                        start=perf_counter();begin=cpu()
                        if name=='exact':
                            run(SimpleNamespace(source=a.source,roster=roster,screen=a.screen,
                                                weights=a.weights,out=job/'out',first_cap=512,final_cap=50000),archive=raw)
                            with (job/'out'/'positives.csv').open() as lab:
                                hits={(int(r['frame1']),int(r['frame2'])) for r in csv.DictReader(lab)}
                            with (job/'out'/'open.csv').open() as lab:
                                if list(csv.DictReader(lab)):raise ValueError('unresolved subset')
                        elif name=='US-align':
                            hits=usalign(a.usalign,raw,ids,job)
                        else:
                            hits=kabsch(raw,ids)
                        wall=perf_counter()-start;core=cpu()-begin
                    if name in all_hits and all_hits[name]!=hits:raise ValueError('different repeat')
                    all_hits[name]=hits
                    hh=hashlib.sha256(np.asarray(sorted(hits),dtype='<i8').tobytes()).hexdigest()
                    w.writerow([a.seed,group,n,n*(n-1)//2,rep,name,len(hits),wall,core,roster_hash,hh]);f.flush()
            print(n,{k:len(v) for k,v in all_hits.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','screen','weights','usalign','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--sizes',type=int,nargs='+',default=[250,500,1000])
    p.add_argument('--seed',type=int,default=20261206)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--include-endpoints',type=Path,help='Positive-only control: include every endpoint from this pair list.')
    study(p.parse_args())
