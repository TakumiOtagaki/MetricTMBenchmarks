"""Count extra cutoff decisions from identical 96-pair pilot query records."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from benchmarks.external_protein_graph import CUTS
from benchmarks.protein_score_transfer import P,prepare,initial,add_upper,read_prior


def run(source,dest):
    with (dest/'transfer_pilot.csv').open('w') as f,(dest/'transfer_pilot_examples.csv').open('w') as ex:
        w=csv.writer(f,lineterminator='\n');ew=csv.writer(ex,lineterminator='\n')
        w.writerow('target cutoff probes geometry_queries successful_queries direct_open metric_open score_open combined_open'.split())
        ew.writerow('target i j excluded_cutoff anchor_i anchor_j anchor_upper_ticks endpoint_cost_1_ticks endpoint_cost_2_ticks propagated_upper_ticks'.split())
        for path in sorted(source.glob('*predictions.npz')):
            z=np.load(path);stem=dest/path.stem;reps,idx,low,up,cost,du,m=prepare(z,stem)
            rec=read_prior([stem.with_suffix('.p1.csv.gz')]);num=len({(r['i'],r['j']) for r in rec});qual=[r for r in rec if r['excluded']=='1']
            matrices={}
            for kind in ('direct','metric','score','both'):
                l,u=initial(low,up,cost,du,kind)
                for r in qual:u=add_upper(u,cost,du,idx[int(r['i'])],idx[int(r['j'])],int(r['cutoff_ticks']),kind)
                matrices[kind]=(l,u)
            examples=0
            for c in CUTS:
                counts=[]
                for kind,(l,u) in matrices.items():counts.append(int(np.triu(m*(l<c*10000)*(u>=c*10000),1).sum()))
                w.writerow([path.stem.split('_')[0],c,num,len(rec),len(qual),*counts])
                for i,j in zip(*np.nonzero(np.triu((matrices['direct'][1]>=c*10000)&(matrices['metric'][1]>=c*10000)&(matrices['score'][1]<c*10000),1))):
                    if examples>=4:break
                    for row in qual:
                        p,q=idx[int(row['i'])],idx[int(row['j'])];cut=int(row['cutoff_ticks'])
                        for a,b in [(p,q),(q,p)]:
                            u=cut+cost[i,a]+cost[j,b]
                            if u<c*10000:
                                ew.writerow([path.stem.split('_')[0],reps[i],reps[j],c,reps[a],reps[b],cut,cost[i,a],cost[j,b],u])
                                break
                        else:continue
                        break
                    examples+=1
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();run(a.source,a.dest)
