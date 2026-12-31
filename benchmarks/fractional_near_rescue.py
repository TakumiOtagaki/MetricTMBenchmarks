"""Try high-precision feasible fractional witnesses only on the direct screen's open pairs."""
import argparse
import csv
import gzip
from decimal import Decimal
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist

from benchmarks.fractional_audit import replay,scale_upper
from benchmarks.fractional_boundary_replay import exact_bound
from benchmarks.fractional_external_audit import protein_scale_upper
from benchmarks.fractional_matching import EdgeSet,full_edges,penalties_for,upper_bound
from benchmarks.fractional_pilot import DEST,groups
from benchmarks.fractional_source_grids import archived_decimals
from benchmarks.test_split import SEED,rna_scale


def run(source,grids,raw,dest,band=False):
    tag='test42' if source.is_dir() else source.stem
    saved={}
    if tag=='test42':
        manifest=groups()
    else:
        with (dest/(tag+'_roster.csv')).open() as f:
            roster={r['archive_identifier']:(int(r['local_index']),int(r['cache_index'])) for r in csv.DictReader(f)}
        with np.load(source) as f:
            coords=f['coords'][[idx for _,idx in sorted(roster.values())]]
    with np.load(dest/(tag+'_certified_labels.npz')) as archive:
        initial={key:archive[key] for key in archive.files}
    route='_band' if band else '_strong'
    bands={}
    metrics=[]
    if band:
        with np.load(dest/(tag+'_precision_band.npz')) as z:
            bands={k:z[k] for k in z.files}
    witness_path=tag+('_band_rescue.csv.gz' if band else '_rescue.csv.gz')
    with gzip.open(dest/witness_path,'wt') as wf,gzip.open(dest/(tag+route+'_open.csv.gz'),'wt') as of:
        witnesses,opened=csv.writer(wf),csv.writer(of)
        witnesses.writerow('target i j resolution upper_numerator upper_denominator edges'.split())
        opened.writerow('target i j'.split())
        for target,labels in initial.items():
            if tag=='test42':
                coords=np.stack([np.load(source/(m['sha256']+'.npy')) for m in manifest[target]])
            with np.load(grids/(target+'.npz')) as z:
                fine=z['fine']
            start=perf_counter()
            n,L,_=coords.shape
            d=max(.5,1.24*np.cbrt(L-15)-1.8) if tag=='T1284' else rna_scale(L)
            dhi=protein_scale_upper(L) if tag=='T1284' else scale_upper(L)
            graph=EdgeSet(L,full_edges(L))
            feat=np.stack([pdist(x) for x in coords])
            ii,jj=np.triu_indices(n,1)
            pending=[]
            orig=np.count_nonzero(labels==0)
            work=np.flatnonzero((labels==0)&bands[target]) if band else np.flatnonzero(labels==0)
            for k in work:
                i,j=ii[k],jj[k]
                pen=penalties_for(feat[i],feat[j],d)
                cert=graph.fractional(pen)
                if upper_bound(L,cert,pen)>=.8:
                    continue
                terms={tuple(map(int,e)):int(v) for e,v in zip(graph.edges[cert.ids],cert.twice)}
                expr=' '.join(f'{a}-{b}-{c}' for (a,b),c in terms.items())
                def lengths(h):
                    return {(a,b):isqrt(sum((int(x)-int(y))**2 for x,y in zip(fine[h,a],fine[h,b]))) for a,b in terms}
                num,den=replay(expr,lengths(i),lengths(j),L,dhi)
                if 5*num<4*den:
                    labels[k]=-1
                    witnesses.writerow([target,i,j,'micro',num,den,expr])
                else:
                    pending.append((k,terms,expr))
            if pending:
                needed={h for k,_,_ in pending for h in (ii[k],jj[k])}
                raw_dec={}
                if tag=='test42':
                    from benchmarks.cif_trace import read_trace
                    seq=''.join(s.strip() for s in (raw/(target+'.fasta')).read_text().splitlines() if not s.startswith('>'))
                    for idx in needed:
                        member=manifest[target][idx]
                        _,dec,_=read_trace((source/(member['sha256']+'.cif')).read_bytes(),seq)
                        raw_dec[idx]=[[Decimal(v) for v in line] for line in dec]
                else:
                    wanted={key for key,(ix,_) in roster.items() if ix in needed}
                    for key,dec in archived_decimals(tag,raw,wanted):
                        raw_dec[roster[key][0]]=[[Decimal(v) for v in line] for line in dec]
                for k,terms,expr in pending:
                    i,j=ii[k],jj[k]
                    num,den=exact_bound((raw_dec[i],raw_dec[j]),terms,tag=='T1284')
                    if 5*num<4*den:
                        labels[k]=-1
                        witnesses.writerow([target,i,j,'exact_decimal',num,den,expr])
            remaining=np.flatnonzero(labels==0)
            metrics.append([target,orig,len(work),orig-len(remaining),len(remaining),perf_counter()-start])
            opened.writerows([target,int(ii[k]),int(jj[k])] for k in remaining)
            saved[target]=labels
    if band:
        with np.load(dest/(tag+'_strong_labels.npz')) as full:
            for t,v in saved.items():
                np.testing.assert_array_equal(v,full[t])
    else:
        np.savez_compressed(dest/(tag+'_strong_labels.npz'),**saved)
    with (dest/(tag+route+'_rescue_cost.csv')).open('w') as f:
        wr=csv.writer(f)
        wr.writerow('target original_open checked additional_negative remain seconds'.split())
        wr.writerows(metrics)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('grids',type=Path)
    p.add_argument('raw',type=Path)
    p.add_argument('--output',type=Path,default=DEST)
    p.add_argument('--band',action='store_true',help='check the numerical band and compare to exhaustive rescue')
    a=p.parse_args()
    run(a.source,a.grids,a.raw,a.output,a.band)
