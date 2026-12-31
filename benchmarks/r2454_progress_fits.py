"""Time frozen R2454 fits at actual output checkpoints, including US-align child CPU."""
import argparse
import csv
import hashlib
import os
import re
import resource
import subprocess
import tarfile
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.test_split import fit, refinement, sites

SEQ = 'GGGCCAUGGGAUGGGAUCUGGG'
ARCHIVE = 'aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685'


def prepare(archive, roster, work):
    from benchmarks.cif_trace import read_trace
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=ARCHIVE:
        raise ValueError('unexpected R2454 archive')
    ids = np.loadtxt(roster,dtype=int)
    wanted = set(ids)
    coords = {}
    work.mkdir(parents=True,exist_ok=True)
    fields = 'group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num'.split()
    with tarfile.open(archive,'r|gz') as tar:
        for entry in tar:
            m = re.fullmatch(r'R2454_all_cifs/Model_(\d+)_[^/]+\.cif',entry.name)
            if not m or int(m[1]) not in wanted:
                continue
            k = int(m[1])
            _,dec,xyz = read_trace(tar.extractfile(entry).read(),SEQ)
            if xyz is None or k in coords:
                raise ValueError('ambiguous or incomplete trace')
            coords[k] = xyz
            with (work/f'm{k}.cif').open('w') as f:
                f.write(f'data_m{k}\n#\nloop_\n'+''.join('_atom_site.'+v+'\n' for v in fields))
                for s,(base,pt) in enumerate(zip(SEQ,dec),1):
                    f.write(f"""ATOM {s} C "C3'" . {base} A 1 {s} ? {' '.join(pt)} 1.0 0.0 {s} {base} A "C3'" 1\n""")
                f.write('#\n')
    if set(coords)!=wanted or len(ids)!=len(wanted) or len(ids)!=1000:
        raise ValueError('frozen model roster mismatch')
    (work/'models.list').write_text(''.join(f'm{k}.cif\n' for k in ids))
    np.save(work/'coords.npy',np.stack([coords[k] for k in ids]))


def children_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime+usage.ru_stime


def measure(method, work, binary, out):
    ids=np.array([int(s[1:-4]) for s in (work/'models.list').read_text().splitlines()])
    pos={k:i for i,k in enumerate(ids)}
    with (out/(method+'-reference.csv')).open() as f:
        expected={(int(r['model_i']),int(r['model_j'])) for r in csv.DictReader(f)}
    found=set()
    confirmed=set()
    if method == 'US-align':
        with (out/'US-align-poses.csv').open() as pose_file:
            confirmed={(int(r['model_i']),int(r['model_j'])) for r in csv.DictReader(pose_file)
                       if int(r['meets_threshold'])}
    actual_hits=0
    with (out/(method+'-progress.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['cpu_s','positives','exclusions','pairs_examined','reported_hits'])
        w.writerow([0,0,0,0,0])
        tick=process_time()
        n=len(ids)
        total=n*(n-1)//2
        if method=='Kabsch':
            x=np.load(work/'coords.npy')
            ii,jj=np.triu_indices(n,1)
            for start in range(0,total,512):
                i,j=ii[start:start+512],jj[start:start+512]
                a,b=x[i],x[j]
                vals=sites(fit(a,b,np.ones((1,22,1))),b,.6)
                hit=refinement(a,b,.6,vals)>=.8
                found.update(zip(ids[i[hit]],ids[j[hit]]))
                w.writerow([process_time()-tick,len(found),0,start+len(i),len(found)])
        else:
            cmd=[binary,'-dir',str(work.resolve())+'/',work/'models.list','-mol','RNA','-TMscore','1','-outfmt','2']
            seen=np.zeros(total,dtype=bool)
            ticks=os.sysconf('SC_CLK_TCK')
            before=children_cpu()
            pattern=re.compile(r'm(\d+)\.cif')
            count=0
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as child:
                stat=Path(f'/proc/{child.pid}/stat')
                for line in child.stdout:
                    if line.startswith('#') or not line.strip():
                        continue
                    l,r,s1,s2,_,_,_,_,m1,m2,length=line.split()
                    a,b=(int(pattern.search(v)[1]) for v in (l,r))
                    i,j=pos[a],pos[b]
                    k=i*(2*n-i-1)//2+j-i-1
                    if not 0<=i<j<n or seen[k] or s1!=s2 or (m1,m2,length)!=('22','22','22'):
                        raise ValueError('invalid fixed-correspondence record')
                    seen[k]=True
                    if float(s1)>=.8:
                        found.add((a,b))
                        actual_hits+=int((a,b) in confirmed)
                    count+=1
                    if count%512==0:
                        fields=stat.read_text().rsplit(')',1)[1].split()
                        cpu=(int(fields[11])+int(fields[12]))/ticks
                        w.writerow([process_time()-tick+cpu,actual_hits,0,count,len(found)])
                if child.wait() or not seen.all():
                    raise ValueError('incomplete US-align output')
            w.writerow([process_time()-tick+children_cpu()-before,actual_hits,0,count,len(found)])
    if found!=expected:
        raise ArithmeticError(f'{method} differs from archived hit IDs')
    print(method,len(found),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='op',required=True)
    prep=sub.add_parser('prepare')
    for k in ('archive','roster','work'):
        prep.add_argument(k,type=Path)
    run=sub.add_parser('run')
    run.add_argument('method',choices=('Kabsch','US-align'))
    for k in ('work','binary','out'):
        run.add_argument(k,type=Path)
    a=p.parse_args()
    if a.op=='prepare':
        prepare(a.archive,a.roster,a.work)
    else:
        measure(a.method,a.work,a.binary,a.out)
