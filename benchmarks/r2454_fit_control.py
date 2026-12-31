"""Measure exhaustive fixed-correspondence US-align and Kabsch on archived R2454 traces."""
import argparse
import csv
from decimal import Decimal
import gzip
import hashlib
from pathlib import Path
import re
import resource
import subprocess
from time import perf_counter,process_time

import numpy as np

from benchmarks.fractional_source_grids import ARCHIVE_SHA
from benchmarks.test_split import fit,refinement,sites


def cpu():
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+child.ru_utime+child.ru_stime


def prepare(a):
    a.output.mkdir(parents=True,exist_ok=False);a.files.mkdir(parents=True,exist_ok=False)
    seq='GGGCCAUGGGAUGGGAUCUGGG'
    with np.load(a.cache) as z:
        ids,grid,unit=z['model_id'],z['raw_decimal'],z['raw_unit']
        if str(z['source_sha256'])!=ARCHIVE_SHA['R2454']:raise ValueError('different source archive')
    rng=np.random.default_rng(a.seed)
    with a.frozen.open() as f:original=[int(r['archive_identifier']) for r in csv.DictReader(f)]
    with a.endpoints.open() as f:pos=sorted({int(r[k]) for r in csv.DictReader(f) for k in ('model_i','model_j')})
    control=sorted(pos+rng.choice(np.setdiff1d(ids,pos),250-len(pos),False).tolist())
    lookup={k:i for i,k in enumerate(ids)}
    for tag,group in [('frozen1000',original),('enriched250',control)]:
        np.savetxt(a.output/(tag+'.txt'),group,fmt='%i')
        (a.files/(tag+'.list')).write_text(''.join(f'm{k}.cif\n' for k in group))
    fields='group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num'.split()
    for k in sorted(set(original)|set(control)):
        idx=lookup[k];scale=int(unit[idx]);power=len(str(scale))-1
        assert scale==10**power
        with (a.files/f'm{k}.cif').open('x') as f:
            f.write(f'data_m{k}\n#\nloop_\n'+''.join('_atom_site.'+item+'\n' for item in fields))
            for t,(base,xyz) in enumerate(zip(seq,grid[idx]),1):
                coord=' '.join(format(Decimal(int(v)).scaleb(-power),'f') for v in xyz)
                f.write(f'''ATOM {t} C "C3'" . {base} A 1 {t} ? {coord} 1.0 0.0 {t} {base} A "C3'" 1\n''')
            f.write('#\n')


def run(a):
    ids=np.loadtxt(a.roster,dtype=np.int64,ndmin=1)
    position={k:i for i,k in enumerate(ids)}
    with np.load(a.cache) as ar:
        loc={k:i for i,k in enumerate(ar['model_id'])}
        subset=[loc[k] for k in ids]
        x=ar['raw_decimal'][subset].astype(float)/ar['raw_unit'][subset,None,None]
    n=len(ids);ii,jj=np.triu_indices(n,1)
    a.output.mkdir(exist_ok=False,parents=True)
    with (a.output/'timings.csv').open('x') as times:
        w=csv.writer(times,lineterminator='\n');w.writerow('method pairs above80 above90 above91 cpu_s wall_s'.split())
        for method in ['US-align','Kabsch']:
            wall=perf_counter();tick=cpu()
            scores=np.zeros(len(ii));seen=np.zeros(len(ii),bool)
            if method=='US-align':
                cmd=[str(a.binary),'-dir',str(a.files.resolve())+'/',str((a.files/(a.roster.stem+'.list')).resolve()),'-mol','RNA','-TMscore','1','-outfmt','2']
                with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as p:
                    for line in p.stdout:
                        if line.startswith('#') or not line.strip():continue
                        left,right,s1,s2,_,_,_,_,m1,m2,alen=line.split()
                        if s1!=s2 or [int(m1),int(m2),int(alen)]!=[22]*3:raise ValueError(('incorrect correspondence',line))
                        i,j=[position[int(re.search(r'm(\d+)\.cif',field).group(1))] for field in (left,right)]
                        if not 0<=i<j<n:raise ValueError('unexpected pair order')
                        k=i*(2*n-i-1)//2+j-i-1
                        if seen[k]:raise ValueError('duplicate comparison')
                        seen[k]=True;scores[k]=float(s1)
                    if p.wait():raise RuntimeError('US-align failure')
                if not seen.all():raise ValueError('missing pair')
            else:
                for pos in range(0,len(ii),512):
                    i,j=ii[pos:pos+512],jj[pos:pos+512]
                    init=sites(fit(x[i],x[j],np.ones((1,22,1))),x[j],.6)
                    scores[pos:pos+len(i)]=refinement(x[i],x[j],.6,init)
            w.writerow([method,len(ii),*[int((scores>=t).sum()) for t in (.8,.9,.91)],cpu()-tick,perf_counter()-wall]);times.flush()
            with gzip.open(a.output/(method+'_hits.csv.gz'),'xt') as f:
                out=csv.writer(f,lineterminator='\n');out.writerow(('model_i','model_j','score'))
                for h in np.flatnonzero(scores>=.8):out.writerow((ids[ii[h]],ids[jj[h]],scores[h]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_subparsers(dest='action',required=True)
    c=mode.add_parser('prepare')
    for k in ('cache','frozen','endpoints','files','output'):c.add_argument(k,type=Path)
    c.add_argument('--seed',type=int,default=20261207)
    r=mode.add_parser('run')
    for k in ('cache','roster','files','binary','output'):r.add_argument(k,type=Path)
    a=p.parse_args()
    if a.action=='prepare':prepare(a)
    else:run(a)
