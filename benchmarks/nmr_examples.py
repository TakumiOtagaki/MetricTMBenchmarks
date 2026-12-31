"""Two deposited-model pairs at opposite extremes of RMSD/TM discordance."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.rigid_pilot import load_cutoff,upper_scale
from benchmarks.test_split import fit,rna_scale


def run(a):
    examples={('2IXZ',5,8),('9OBM',8,9)}
    with gzip.open(a.scores,'rt') as src:
        poses={(r['target'],int(r['a']),int(r['b'])):r for r in csv.DictReader(src)
               if r['kind']=='native' and (r['target'],int(r['a']),int(r['b'])) in examples}
    if poses.keys()!=examples:
        raise ValueError('missing example')
    fn=load_cutoff(a.lib)
    with np.load(a.cache) as data, a.out.open('x') as f, a.out.with_suffix('.bounds.csv').open('x') as b:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target a b site scale rmsd_angstrom residual_in_tm_pose site_score'.split())
        c=csv.writer(b,lineterminator='\n')
        c.writerow('target a b cutoff_num cutoff_den rejected rotations translations'.split())
        for (t,i,j),r in sorted(poses.items()):
            x,y=data[t+'_native'][[i-1,j-1]]
            L=len(x);d=rna_scale(L)
            q=np.array([int(r['q'+k]) for k in 'xyzw'])
            shift=np.array([int(r['t'+k]) for k in 'xyz'])/10000.
            radii=np.linalg.norm(x@Rotation.from_quat(q).as_matrix()+shift-y,axis=1)
            rmsd=np.sqrt(np.square(fit(x[None],y[None],np.ones((1,L,1)))[0]-y).sum()/L)
            w.writerows([t,i,j,k+1,d,rmsd,v,1/(1+(v/d)**2)] for k,v in enumerate(radii))
            g=data[t+'_medium'][[i-1,j-1]]
            g=np.ascontiguousarray(g-((g.max(axis=1)+g.min(axis=1))//2)[:,None,:])
            # Lower cutoffs first confirmed by the screened graph. Additional tests
            # tighten an interval only when the entire pose domain is excluded.
            for k in ([8000,7900,7850,7840,7838] if t=='2IXZ' else [8650,8500,8400,8350,8300]):
                stats=np.zeros(4,np.int64)
                flag=fn(g[0],g[1],L,upper_scale(L,100000),15000,21,stats,k,10000,4)
                if flag<0:
                    raise ValueError('invalid integer cover')
                c.writerow([t,i,j,k,10000,flag,*stats[:2]]);b.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','scores','lib','out'):
        p.add_argument(key,type=Path)
    run(p.parse_args())
