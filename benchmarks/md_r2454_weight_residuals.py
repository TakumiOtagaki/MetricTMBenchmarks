"""Consume unclassified edges from the weighted-curvature run and certify their poses/covers."""
import argparse
import csv
from pathlib import Path
from time import monotonic,sleep
import numpy as np

from benchmarks.md_r2454_adaptive_edges import Certifier,HEADER


def run(folder,source,library,weight,base,output,prior,minutes,wait):
    engine=Certifier(source,library)
    with np.load(base) as z:
        cells=z['state'].copy();ids=z['id']
    np.testing.assert_array_equal(ids,engine.ids)
    n=len(ids);expected=int((cells==0).sum())
    covered={}
    for path in [*prior,*([output] if output.exists() else [])]:
        with path.open() as f:
            for r in csv.DictReader(f):
                pair=tuple(sorted((int(r['archive_i']),int(r['archive_j']))))
                val=int(r['certified'])
                if val:
                    if pair in covered and covered[pair]!=val:raise ArithmeticError('Conflicting prior results')
                    covered[pair]=val
    origin=monotonic();seen=set();rigid_trials=0
    with output.open('a') as out:
        writer=csv.writer(out,lineterminator='\n')
        if out.tell()==0:writer.writerow((*HEADER,'flat'))
        while monotonic()-origin<minutes*60:
            rows=0;todo=[]
            if weight.exists():
                with weight.open() as f:
                    for r in csv.DictReader(f):
                        if not r.get('answer') or r['answer'] not in ('U','R','A'):continue
                        rows+=1
                        flat=int(r['flat'])
                        if flat in seen:continue
                        i,j=sorted((engine.by_id[int(r['archive_i'])],engine.by_id[int(r['archive_j'])]))
                        if n*i-i*(i+1)//2+j-i-1!=flat or cells[flat]!=0:
                            raise ArithmeticError('Weighted report refers to a different source roster')
                        seen.add(flat)
                        pair=tuple(sorted((int(ids[i]),int(ids[j]))))
                        if r['answer']!='U':
                            if pair in covered and (covered[pair]==1)!=(r['answer']=='A'):
                                raise ArithmeticError('Two independent source procedures disagree')
                        elif pair not in covered:todo.append((flat,*pair))
            for flat,a,b in todo:
                result=engine.one(a,b,12000,23,True)
                writer.writerow((a,b,*result,12000,23,flat));out.flush()
                if result[0]:covered[a,b]=result[0]
                rigid_trials+=1
                if rigid_trials%100==0:print('weighted rows seen, rigid completions, wall seconds:',
                                             len(seen),rigid_trials,int(monotonic()-origin),flush=True)
            if rows>=expected:
                if rows!=expected or len(seen)!=expected:raise ArithmeticError('Incomplete or duplicate weight roster')
                break
            if not wait:break
            sleep(2)
    print('source rows, total scheduled in weight run, new rigid trials:',len(seen),expected,rigid_trials,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','source','library','weight','base','output'):p.add_argument(k,type=Path)
    p.add_argument('--prior',nargs='*',type=Path,default=[])
    p.add_argument('--minutes',type=float,default=90);p.add_argument('--wait',action='store_true')
    a=p.parse_args();run(a.folder,a.source,a.library,a.weight,a.base,a.output,a.prior,a.minutes,a.wait)
