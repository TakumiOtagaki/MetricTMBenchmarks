"""Blind the single-start fitter to the poses used to certify deposited NMR pairs."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import hashlib
from pathlib import Path

import gemmi
import numpy as np
from benchmarks.test_split import fit, refinement, rna_scale, sites


def run(data, fasta, previous, output):
    if previous.is_file():
        entries={}
        pairs=defaultdict(dict)
        with previous.open() as f:
            for r in csv.DictReader(f):
                entries[r['target']]={'native_sha256':r['native_sha256']}
                pairs[r['target']][r['scale'],int(r['a']),int(r['b'])]=Fraction(int(r['lower_num']),int(r['lower_den']))
    else:
        entries = {}
        for name in ('nmr_manifest','nmr_holdout_manifest'):
            with (previous/(name+'.csv')).open() as f:
                entries.update({r['target']:r for r in csv.DictReader(f) if r['status']=='included'})
        pairs=defaultdict(dict)
        for mode, files in [('standard',['nmr_standard_replayed','nmr_holdout_standard_replayed']),
                            ('2A',['nmr_scale2_replayed','nmr_scale2_boundary_replay','nmr_holdout_d2_initial_replayed',
                                   'nmr_holdout_d2_firstbatch_source','nmr_holdout_d2_secondbatch_source','nmr_holdout_d2_lastbatch_source'])]:
            for name in files:
                with (previous/(name+'.csv')).open() as f:
                    for r in csv.DictReader(f):
                        if r['kind']!='native':continue
                        value=Fraction(int(r['verified_numerator']),int(r['verified_denominator']))
                        if value>=Fraction(4,5):
                            k=(mode,int(r['a']),int(r['b']))
                            group=pairs[r['target']]
                            group[k]=max(group.get(k,0),value)
    with output.open('w') as f:
        w=csv.writer(f, lineterminator='\n')
        w.writerow('target L scale a b single10 single200_if_miss lower_num lower_den native_sha256'.split())
        for target,groups in sorted(pairs.items()):
            raw=(data/(target+'.cif')).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=entries[target]['native_sha256']:
                raise ValueError('source mismatch')
            seq=''.join((fasta/(target+'.fasta')).read_text().splitlines()[1:])
            cif=gemmi.cif.read_string(raw.decode()).sole_block()
            cols='pdbx_PDB_model_num label_atom_id label_asym_id label_seq_id label_comp_id label_alt_id Cartn_x Cartn_y Cartn_z'.split()
            model=defaultdict(dict);chains=set()
            for n,site,chain,idx,res,alt,*xyz in cif.find('_atom_site.',cols):
                if gemmi.cif.as_string(site)!="C3'":continue
                idx=int(idx)
                if alt not in ('.','?') or seq[idx-1]!=res or idx in model[int(n)]:
                    raise ValueError('ambiguous correspondence')
                model[int(n)][idx]=xyz
                chains.add(chain)
            if len(chains)!=1:raise ValueError('ambiguous chain')
            co={n:np.array([v[i] for i in range(1,len(seq)+1)],float) for n,v in model.items()}
            for mode in ('standard','2A'):
                keys=[k for k in groups if k[0]==mode]
                if not keys:continue
                d=rna_scale(len(seq)) if mode=='standard' else 2.
                x=np.stack([co[i] for _,i,j in keys]);y=np.stack([co[j] for _,i,j in keys])
                z=fit(x,y,np.ones((1,len(seq),1)));base=refinement(x,y,d,sites(z,y,d))
                for k,(key,score) in enumerate(zip(keys,base)):
                    long=''
                    if score<.8:
                        pose=z[k:k+1]
                        for _ in range(200):
                            pose=fit(x[k:k+1],y[k:k+1],sites(pose,y[k:k+1],d)[:,:,None]**2)
                        long=sites(pose,y[k:k+1],d).mean()
                    value=groups[key]
                    w.writerow([target,len(seq),*key,score,long,value.numerator,value.denominator,entries[target]['native_sha256']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','fasta','previous','output'):p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
