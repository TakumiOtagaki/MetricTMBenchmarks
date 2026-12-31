"""Model-to-reference audit on four CASP16 ZTP riboswitch targets."""
import argparse
import csv
import hashlib
import subprocess
import tarfile
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.certificate_audit import lower_bound, scale_interval, transform
from benchmarks.fractional_matching import EdgeSet, full_edges, penalties_for, upper_bound
from benchmarks.test_split import SEED, fit, rna_scale, sites


def strict_trace(raw):
    rows={}
    chain=None
    for line in raw.decode().splitlines():
        if not line.startswith(('ATOM  ','HETATM')) or line[12:16].strip()!="C3'":
            continue
        if line[16]!=' ' or line[26]!=' ':
            raise ValueError('alternate, insertion or ambiguous site')
        if chain is None: chain=line[21]
        if chain!=line[21]: raise ValueError('multiple chains')
        i=int(line[22:26]); base=line[17:20].strip()
        if i in rows or base not in ('A','C','G','U'): raise ValueError('noncanonical or duplicate site')
        pos=tuple(Fraction(line[k:k+8].strip()) for k in [30,38,46])
        rows[i]=(base,pos)
    if not rows: raise ValueError('empty trace')
    return rows


def official(path,targets):
    result={}
    target=''
    for line in path.read_text().splitlines():
        if line.startswith('Target: '):
            target=line.split()[1]
        fields=line.split()
        if target not in targets:
            continue
        if fields and fields[0].isdigit() and fields[1].startswith(target+'TS') and fields[6]!='-':
            if (target,fields[1]) in result: raise ValueError('duplicate assessment row')
            result[target,fields[1]]=float(fields[6])
    return result


def read_usalign(binary,model,ref):
    out=subprocess.run([binary,model,ref,'-mol','RNA','-TMscore','1','-outfmt','2'],
                       capture_output=True,check=True,text=True)
    rows=[line.split() for line in out.stdout.splitlines() if line and line[0]!='#']
    if len(rows)!=1: raise ValueError(out.stdout)
    r=rows[0]
    return float(r[3]),tuple(map(int,r[-3:]))


def improve(x,y,d,initial):
    pose=initial
    best=sites(pose,y,d).mean(axis=1)
    result=pose.copy()
    for _ in range(10):
        s=sites(pose,y,d)
        pose=fit(x,y,s[:,:,None]**2)
        score=sites(pose,y,d).mean(axis=1)
        take=score>best
        result[take]=pose[take]
        best=np.maximum(best,score)
    return best,result


def study(root,out,binary,targets):
    from benchmarks.reference_pose_pilot import trace_file
    from benchmarks.verify_witnesses import replay

    labels=official(root/'scores.csv',targets)
    with out.open('x') as f, out.with_suffix('.inputs.csv').open('x') as m, TemporaryDirectory() as tmp:
        w=csv.writer(f,lineterminator='\n'); meta=csv.writer(m,lineterminator='\n')
        w.writerow('target model observed_length submitted_length official local_usalign local_trace kabsch refined fragment4 random4 neighbor4 upper verified_lower_num verified_lower_den qx qy qz qw tx ty tz'.split())
        meta.writerow('target file sha256 status'.split())
        for target in targets:
            refpath=root/'Targets_RNA'/(target+'.pdb')
            raw=refpath.read_bytes()
            ref=strict_trace(raw)
            meta.writerow([target,refpath.name,hashlib.sha256(raw).hexdigest(),'reference'])
            ids=sorted(ref); seq=''.join(ref[i][0] for i in ids)
            ydec=[ref[i][1] for i in ids]; native=np.array(ydec,float)
            L=len(ids); d=rna_scale(L)
            refcopy=trace_file(tmp,'ref',seq,native)
            tarpath=root/'submissions'/(target+'.tar.gz')
            meta.writerow([target,tarpath.name,hashlib.sha256(tarpath.read_bytes()).hexdigest(),'submissions'])
            members=[]; failed=set()
            with tarfile.open(tarpath) as tar:
                for member in tar:
                    if not member.isfile(): continue
                    name=Path(member.name).name
                    raw=tar.extractfile(member).read()
                    digest=hashlib.sha256(raw).hexdigest()
                    if (target,name) not in labels:
                        meta.writerow([target,name,digest,'no_official_row']);continue
                    try:
                        r=strict_trace(raw)
                        if any(i not in r or r[i][0]!=ref[i][0] for i in ids):
                            raise ValueError('reference correspondence incomplete')
                    except ValueError as error:
                        failed.add(name)
                        meta.writerow([target,name,digest,str(error)])
                        continue
                    original=Path(tmp)/name
                    original.write_bytes(raw)
                    us,counts=read_usalign(binary,original,refpath)
                    positions=[r[i][1] for i in ids]
                    normalized=trace_file(tmp,'observed',seq,np.array(positions,float))
                    fixed,fcounts=read_usalign(binary,normalized,refcopy)
                    if fcounts!=(L,L,L):
                        raise ValueError('normalized trace residue count mismatch')
                    members.append((name,positions,len(r),us,fixed))
                    meta.writerow([target,name,digest,'complete_reference_mapping'])
            members.sort()
            if not members:
                meta.writerow([target,refpath.name,'','no_eligible_models'])
                continue
            listed={name for t,name in labels if t==target}
            for name in sorted(listed-{v[0] for v in members}-failed):
                meta.writerow([target,name,'','missing_submission'])
            x=np.array([v[1] for v in members],float); n=len(x); y=np.broadcast_to(native,x.shape)
            wt=np.ones((1,L,1)); z=fit(x,y,wt)
            direct=sites(z,y,d).mean(axis=1)
            base,poses=improve(x,y,d,z)
            best=base.copy(); best_pose=poses.copy()
            graph=EdgeSet(L,full_edges(L)); feat=graph.features(x)
            ref_feat=graph.features(native[None])[0]
            rng=np.random.default_rng(SEED+int(target[1:].split('s')[0]))
            # Eight prespecified model-only signatures choose four intermediate models.
            use=rng.choice(feat.shape[1],min(feat.shape[1],8*(L//2)),replace=False)
            sampled=feat[:,use]
            near=np.stack([np.mean(abs(sampled-p),axis=1) for p in sampled])
            np.fill_diagonal(near,np.inf)
            indexes={'neighbor4':np.argsort(near,axis=1,kind='stable')[:,:4],
                     'random4':np.stack([rng.choice(np.delete(np.arange(n),i),4,replace=False) for i in range(n)])}
            methods={}
            for mode in ('fragment4','random4','neighbor4'):
                peak=base.copy()
                for k,start in enumerate(np.linspace(0,L-L//2,4,dtype=int)):
                    if mode=='fragment4':
                        mask=np.zeros_like(wt);mask[:,start:start+L//2]=1
                        initial=fit(x,y,mask)
                    else:
                        initial=fit(x,z[indexes[mode][:,k]],wt)
                    val,pos=improve(x,y,d,initial)
                    keep=val>best
                    best_pose[keep]=pos[keep]; best=np.maximum(best,val)
                    peak=np.maximum(peak,val)
                methods[mode]=peak
            for i,(name,xdec,submitted,us,fixed) in enumerate(members):
                rot,trans=transform(x[i],best_pose[i])
                dlo=scale_interval(L)[0]
                gx=np.rint(x[i]*10000).astype(np.int64);gy=np.rint(native*10000).astype(np.int64)
                _,quat,tr=lower_bound(gx,gy,rot,trans,dlo)
                pose=dict(zip('qx qy qz qw tx ty tz'.split(),(*quat,*tr)))
                lo=replay(xdec,ydec,pose,Fraction(dlo,10000))
                p=penalties_for(feat[i],ref_feat,d); upper=upper_bound(L,graph.fractional(p),p)
                if float(lo)>upper+1e-12 or fixed>upper+.000051:
                    raise ArithmeticError('score exceeds structural upper bound')
                w.writerow([target,name,L,submitted,labels[target,name],us,fixed,direct[i],base[i],
                            *[methods[k][i] for k in ('fragment4','random4','neighbor4')],upper,
                            lo.numerator,lo.denominator,*quat,*tr])
            f.flush();m.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('root','output','usalign'): p.add_argument(field,type=Path)
    p.add_argument('--targets',nargs='+',default=['R1261','R1262','R1263','R1264'])
    a=p.parse_args();study(a.root,a.output,a.usalign,a.targets)
