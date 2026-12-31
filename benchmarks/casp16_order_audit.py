"""Can a verified pose reverse the official order of two submitted model scores?"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.casp16_pose_audit import strict_trace
from benchmarks.certificate_audit import lower_bound, scale_interval
from benchmarks.remaining_poses import explore
from benchmarks.rigid_pilot import load_cutoff
from benchmarks.test_split import SEED,rna_scale
from benchmarks.verify_witnesses import replay


def choose(rows):
    candidates=[]
    for a in rows:
        for b in rows:
            # The displayed scores differ by at least 0.002, and the witness
            # advantage over the competing fits is at least half a display unit.
            if int(round(1000*float(b['official'])))-int(round(1000*float(a['official'])))<2: continue
            advantage=a['lo']-max(b['lo'],Fraction(b['local_trace']))
            if advantage>Fraction(1,2000): candidates.append((advantage,a['model'],b['model']))
    return max(candidates,default=None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','scores','lib','output'):p.add_argument(name,type=Path)
    p.add_argument('--nodes',type=int,default=20000)
    p.add_argument('--translation-depth',type=int,default=14)
    args=p.parse_args()
    with args.scores.open() as f: data=list(csv.DictReader(f))
    fn=load_cutoff(args.lib)
    with args.output.open('x') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow('target model_a model_b displayed_a displayed_b lower_a lower_b tau_num tau_den b_excluded rotations translation_cells seconds aqx aqy aqz aqw atx aty atz bqx bqy bqz bqw btx bty btz'.split())
        for target in sorted(set(r['target'] for r in data)):
            rows=[r for r in data if r['target']==target and abs(Fraction(r['official'])-Fraction(r['local_trace']))<=Fraction(55,100000)]
            for r in rows: r['lo']=Fraction(int(r['verified_lower_num']),int(r['verified_lower_den']))
            choice=choose(rows)
            if choice is None:continue
            _,name_a,name_b=choice
            ref=strict_trace((args.root/'Targets_RNA'/(target+'.pdb')).read_bytes())
            ids=sorted(ref); ydec=[ref[i][1] for i in ids];y=np.array(ydec,float); L=len(ids);dlo,dhi=scale_interval(L)
            selected={}
            with tarfile.open(args.root/'submissions'/(target+'.tar.gz')) as tar:
                for member in tar:
                    name=Path(member.name).name
                    if name in (name_a,name_b):
                        model=strict_trace(tar.extractfile(member).read())
                        if any(ref[j][0]!=model[j][0] for j in ids):raise ValueError(name)
                        selected[name]=[model[j][1] for j in ids]
            lowers=[];witnesses=[];grids=[]
            for name in (name_a,name_b):
                old=next(r for r in rows if r['model']==name)
                witness=[int(old[k]) for k in 'qx qy qz qw tx ty tz'.split()]
                xdec=selected[name]; x=np.array(xdec,float);gx=np.rint(x*10000).astype(np.int64);gy=np.rint(y*10000).astype(np.int64)
                best=old['lo']
                # Same multistart policy for both candidates, independent of score order.
                rng=np.random.default_rng([SEED,int.from_bytes(name.encode(),'little')])
                _,rot,trans,_,_=explore(x,y,rna_scale(L),rng,96,64)
                _,qq,tt=lower_bound(gx,gy,rot,trans,dlo)
                pose=dict(zip('qx qy qz qw tx ty tz'.split(),(*qq,*tt)))
                value=replay(xdec,ydec,pose,Fraction(dlo,10000))
                if value>best: best=value;witness=[*qq,*tt]
                lowers.append(best);witnesses.extend(witness);grids.append(gx)
            num=lowers[0].numerator*10000//lowers[0].denominator
            stats=np.zeros(4,dtype=np.int64);start=perf_counter()
            status=-2
            if lowers[1]<Fraction(num,10000):
                status=fn(grids[1],gy,L,dhi,args.nodes,args.translation_depth,stats,num,10000,2)
                if status<0:raise ValueError('invalid cover inputs')
            meta={r['model']:r for r in rows}
            w.writerow([target,name_a,name_b,meta[name_a]['official'],meta[name_b]['official'],*map(str,lowers),
                        num,10000,status,stats[0],stats[1],perf_counter()-start,*witnesses])
            out.flush()


if __name__=='__main__':main()
