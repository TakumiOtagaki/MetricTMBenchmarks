"""Full-roster US-align display on extracted C-alpha traces at original mmCIF precision."""
import argparse
import csv
import gzip
import hashlib
import re
import resource
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.external_protein_graph import CUTS

COLUMNS='group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num'.split()
AA=dict(zip('ARNDCQEGHILKMFPSTWYV','ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split()))

def run(z,seq,binary,report):
    x=z['decimals'];L=x.shape[1]
    if len(seq)!=L:raise ValueError('sequence length mismatch')
    with TemporaryDirectory() as tmp:
        tree=Path(tmp);all_names=[]
        for k,xyz in enumerate(x):
            name=f'm{k:03d}.cif';all_names.append(name)
            with (tree/name).open('w') as f:
                f.write('data_structure\n#\nloop_\n')
                f.writelines('_atom_site.'+key+'\n' for key in COLUMNS)
                for i,(cc,site) in enumerate(zip(seq,xyz),1):
                    a=AA[cc]
                    f.write(f'ATOM {i} C CA . {a} A 1 {i} ? '+ ' '.join(site)+f' 1.0 0 {i} {a} A CA 1\n')
                f.write('#\n')
        listing=tree/'list';listing.write_text('\n'.join(all_names)+'\n')
        cmd=[str(binary),'-dir',str(tree)+'/',str(listing),'-mol','prot','-TMscore','1','-outfmt','2']
        cpu=lambda:sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
        start=perf_counter();prev=cpu()
        got=subprocess.run(cmd,text=True,capture_output=True,check=True)
        elapsed=perf_counter()-start;child=cpu()-prev;seen=set()
        with gzip.open(report,'xt') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['i','j','displayed_TM'])
            for row in got.stdout.splitlines():
                if not row.strip() or row.startswith('#'):continue
                a,b,s,t,_,_,_,_,n,m,l=row.split()
                i,j=[int(re.search(r'm(\d+)[.]cif',p).group(1)) for p in (a,b)]
                if s!=t or tuple(map(int,(n,m,l)))!=(L,L,L) or (i,j) in seen or not 0<=i<j<len(x):
                    raise ValueError(row)
                seen.add((i,j));w.writerow([i,j,s])
        if len(seen)!=len(x)*(len(x)-1)//2:raise ValueError('missing PDB pair')
        return elapsed,child,len(seen)

def summarize(src,dest):
    with (dest/'usalign_classification.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('pool cutoff certified_yes_display_yes certified_yes_display_no certified_no_display_yes certified_no_display_no unknown_display_yes unknown_display_no'.split())
        for path in sorted(dest.glob('*.usalign.csv.gz')):
            pool=path.name.split('.')[0];z=np.load(src/(pool+'.npz'));cl=z['geometry_class'];reps=np.unique(cl,return_index=True)[1]
            with gzip.open(dest/(pool+'.states.csv.gz'),'rt') as r:
                labels={(int(e['i']),int(e['j'])):e['states_70_75_80_85_90_95'] for e in csv.DictReader(r)}
            counts=np.zeros((len(CUTS),6),int)
            with gzip.open(path,'rt') as r:
                for e in csv.DictReader(r):
                    a,b=sorted([int(reps[cl[int(e[c])]]) for c in ('i','j')]);s=Fraction(e['displayed_TM'])
                    states='A'*len(CUTS) if a==b else labels[a,b]
                    for j,c in enumerate(CUTS):
                        counts[j,2*'ARU'.index(states[j])+int(s*100<c)]+=1
            for cutoff,row in zip(CUTS,counts):w.writerow([pool,cutoff,*row])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','summarize'])
    p.add_argument('source',type=Path);p.add_argument('dest',type=Path);p.add_argument('--binary',type=Path)
    p.add_argument('--fasta',type=Path);p.add_argument('--roster',choices=['nmr','predictions'],default='nmr')
    a=p.parse_args()
    if a.action=='summarize':summarize(a.source,a.dest)
    else:
        digest=hashlib.sha256(a.binary.read_bytes()).hexdigest()
        with (a.dest/(a.roster+'_usalign_times.csv')).open('x') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['pool','wall_seconds','child_CPU_seconds','pairs','binary_sha256'])
            for path in sorted(a.source.glob('*_'+a.roster+'.npz')):
                tag=path.stem.split('_')[0];seq=''.join(l for l in (a.fasta/(tag+'_protein.fasta')).read_text().splitlines() if not l.startswith('>'))
                w.writerow([path.stem,*run(np.load(path),seq,a.binary.resolve(),a.dest/(path.stem+'.usalign.csv.gz')),digest]);f.flush()
