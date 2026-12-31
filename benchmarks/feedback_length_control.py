"""Run one isolated synthetic RNA length control (prepared inputs, fixed correspondence)."""
import argparse
import resource
import subprocess
import tempfile
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.test_split import SEED, fit, index, matching, rna_scale, sites


def trace_file(folder,name,seq,coords):
    path=Path(folder)/(name+'.pdb')
    with path.open('w') as f:
        for i,(base,(x,y,z)) in enumerate(zip(seq,coords),1):
            f.write(f"ATOM  {i:5d}  C3' {base:>3} A{i:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
        f.write("END\n")
    return path


def pool():
    rng=np.random.default_rng(SEED)
    co=[]
    for _ in range(5):
        step=rng.normal(size=(1000,3))
        walk=np.cumsum(5.9*step/np.linalg.norm(step,axis=1,keepdims=True),axis=0)
        for noise in (.1,.2,.4,1,2,4):
            co.append(walk+rng.normal(0,noise,size=walk.shape))
    return np.round(co,3)


def measure(co,seq,binary):
    length=len(seq)
    i,j=np.triu_indices(len(co),1)
    d=rna_scale(length)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        paths=[trace_file(tmp,f'm{k:02d}',seq,x) for k,x in enumerate(co)]
        roster=root/'models.txt'
        roster.write_text(''.join(path.name+'\n' for path in paths))
        samples=[]
        for _ in range(3):
            tick=process_time()
            frame,features=index(co,SEED)
            ref=fit(co,co[:1],np.ones((1,length,1)))
            spokes=sites(ref,co[:1],d).mean(axis=1)
            pivot=(i!=0)&((np.sqrt(1-spokes[i])+np.sqrt(1-spokes[j]))<=np.sqrt(.2))
            common=sites(frame[i],frame[j],d).mean(axis=1)
            direct=(common>=.8)|((i==0)&(spokes[j]>=.8))
            ub=matching(features,i,j,d,length)
            reject=ub<.8
            if np.any(reject & (direct|pivot)):
                raise ArithmeticError('inconsistent float bounds')
            samples.append(process_time()-tick)
        cpu=float(np.median(samples))
        mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        before=resource.getrusage(resource.RUSAGE_CHILDREN)
        usage=root/'memory.txt'
        out=subprocess.run(['/usr/bin/time','-f','%M','-o',usage,binary,'-dir',tmp+'/',roster,'-mol','RNA','-TMscore','1','-outfmt','2'],capture_output=True,text=True,check=True)
        after=resource.getrusage(resource.RUSAGE_CHILDREN)
        rows=[s.split() for s in out.stdout.splitlines() if s and not s.startswith('#')]
        expected={(paths[u].name,paths[v].name) for u,v in zip(i,j)}
        if len(rows)!=len(i) or {(r[0].split(":")[0],r[1].split(":")[0]) for r in rows}!=expected or any(list(map(int,r[-3:]))!=[length]*3 for r in rows):
            raise ValueError((len(rows),rows[:1],out.stderr[:500],out.stdout[:500]))
        return (length,len(i),int(pivot.sum()),int((pivot&~direct).sum()),int((pivot|direct).sum()),int(reject.sum()),int((~(direct|pivot|reject)).sum()),cpu,mem,after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,int(usage.read_text()),sum(float(r[2])>=.8 for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('length',type=int,choices=(25,50,100,200,500,1000))
    p.add_argument('binary',type=Path)
    args=p.parse_args()
    print(*measure(pool()[:,:args.length].copy(),'A'*args.length,args.binary),sep=',')
