"""Evaluate fixed CASP16 groups using FR3D annotations of all-atom structures."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import csv
import gzip
import hashlib
import io
from pathlib import Path
import re
import tarfile
import tempfile
import warnings

BASES={'A','C','G','U'}
RING={'N1','C2','N3','C4','C5','C6'}
ALLOWED={'AU','UA','GC','CG','GU','UG'}


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def complete_sites(raw):
    seq={}
    atoms=defaultdict(set)
    for line in raw.decode('ascii').splitlines():
        if not line.startswith(('ATOM  ','HETATM')) or line[16]!=' ' or line[26]!=' ':continue
        base=line[17:20].strip()
        if base not in BASES:continue
        i=int(line[22:26])
        if i in seq and seq[i]!=base:raise ValueError('ambiguous site sequence')
        seq[i]=base
        atoms[i].add(line[12:16].strip())
    return {i:b for i,b in seq.items() if RING|{"C3'"}<=atoms[i]}


def annotate(raw,path,refsites):
    from fr3d.classifiers import NA_pairwise_interactions as na
    from Bio.PDB.PDBExceptions import PDBConstructionWarning
    seq=complete_sites(raw)
    if any(seq.get(i)!=b for i,b in refsites.items()):return None,len(refsites.keys()&seq.keys())
    path.write_bytes(raw)
    na.verbose=0
    with warnings.catch_warnings(),redirect_stdout(io.StringIO()):
        warnings.simplefilter('ignore',PDBConstructionWarning)
        values=na.generatePairwiseAnnotation(str(path),category='basepair',output_format='',return_format='interaction_to_tuples')
    if not isinstance(values,dict):raise ValueError('FR3D annotation failed')
    edges=set()
    for name,tuples in values.items():
        if not re.fullmatch(r'[ct][wWhHsS][wWhHsS]',name):continue
        for left,right,_ in tuples:
            x,y=[k.split('|') for k in (left,right)]
            if x[1]!=y[1] or x[2]!=y[2]:continue
            i,j=int(x[4]),int(y[4])
            if i not in refsites or j not in refsites or i==j:continue
            if (refsites[i],refsites[j])!=(x[3],y[3]):raise ValueError('FR3D residue ID mismatch')
            face=name[1:].upper()
            if i>j:i,j,face=j,i,face[::-1]
            edges.add((i,j,name[0]+face,int(name=='cWW' and refsites[i]+refsites[j] in ALLOWED)))
    return sorted(edges),len(refsites)


def run(a):
    roster=read(a.results/'casp16_consensus.models.csv')
    groups={(r['target'],r['name']) for r in read(a.results/'casp16_joint_clique.poses.csv')}
    hashes={(r['target'],r['file']):r['sha256'] for fname in ('casp16_pose.inputs.csv','casp16_ribozyme.inputs.csv') for r in read(a.results/fname)}
    a.output.mkdir(exist_ok=False,parents=True)
    with (a.output/'models.csv').open('x') as log,gzip.open(a.output/'edges.csv.gz','xt') as dest,tempfile.TemporaryDirectory() as tmp:
        mw=csv.writer(log,lineterminator='\n')
        mw.writerow('target model source_sha256 group evaluated reference_sites observed_sites unique_interactions canonical_cww'.split())
        ew=csv.writer(dest,lineterminator='\n')
        ew.writerow('target model i j family canonical_cww'.split())
        for target in sorted({r['target'] for r in roster}):
            refpath=a.root/'Targets_RNA'/(target+'.pdb')
            refraw=refpath.read_bytes()
            if hashlib.sha256(refraw).hexdigest()!=hashes[target,refpath.name]:raise ValueError(target)
            refsites=complete_sites(refraw)
            def save(name,raw,expected,group):
                sha=hashlib.sha256(raw).hexdigest()
                if sha!=expected:raise ValueError(name)
                edges,observed=annotate(raw,Path(tmp)/(name+'.pdb'),refsites)
                mw.writerow((target,name,sha,group,int(edges is not None),len(refsites),observed,
                             '' if edges is None else len(edges),'' if edges is None else sum(e[-1] for e in edges)))
                if edges is not None:
                    ew.writerows((target,name,*e) for e in edges)
                log.flush();dest.flush()
            save('experimental',refraw,hashes[target,refpath.name],'native')
            archive=a.root/'submissions'/(target+'.tar.gz')
            if hashlib.sha256(archive.read_bytes()).hexdigest()!=hashes[target,archive.name]:raise ValueError(archive)
            wanted={r['model']:r['sha256'] for r in roster if r['target']==target and r['status']=='included'}
            with tarfile.open(archive) as tar:
                for member in tar:
                    name=Path(member.name).name
                    if name in wanted and member.isfile():
                        save(name,tar.extractfile(member).read(),wanted.pop(name),int((target,name) in groups))
            if wanted:raise ValueError(('incomplete model roster',wanted))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','results','output'):p.add_argument(k,type=Path)
    run(p.parse_args())
