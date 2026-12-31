"""Replay label-conditioned geometry for particularly close R2454 archive pairs."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.anchor_envelope import single_anchor_curves,conditional_ranges
from benchmarks.anchor_source import verify_curves,recover_bounds
from benchmarks.curvature_benchmark import load_kernel
from benchmarks.curvature_catalogue import call


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('pairs',nargs='*',help='archive IDs as 7305,7872')
    p.add_argument('--csv',type=Path,nargs='*',default=[])
    p.add_argument('--original-exact',action='store_true',help='parse original CIFs, verify the exact 1e-6 Å lattice and omit the source error term')
    p.add_argument('--stationary',action='store_true')
    p.add_argument('--joint',action='store_true',help='add the global mean constraint to score endpoint bounds')
    p.add_argument('--cap',type=int,default=100000)
    p.add_argument('--lib',type=Path,default=Path('/tmp/mt-weight-curvature.so'))
    a=p.parse_args()
    requests={tuple(sorted(map(int,s.split(',')))) for s in a.pairs}
    for path in a.csv:
        with path.open() as f:
            for r in csv.DictReader(f):
                if r.get('answer','U')=='U':requests.add(tuple(sorted((int(r['archive_i']),int(r['archive_j'])))))
    fn=load_kernel(a.lib)
    with np.load('/tmp/metrictm-md/R2454_full_grids.npz') as ar:
        g,ids=ar['rigid'],ar['model_id']
        if str(ar['source_sha256'])!='aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685':raise ValueError('unexpected grid')
    d=180000;bins=512
    lookup={int(v):i for i,v in enumerate(ids)}
    with gzip.open(a.out,'xt') as f:
        w=csv.writer(f);w.writerow('archive_i archive_j cap answer nodes bins lo hi curve_s proof_s kernel_s weights quaternion lower integer_curve units rounding'.split())
        for si,sj in sorted(requests):
            x,y=g[lookup[si]],g[lookup[sj]]
            units=300000;rounding=1
            if a.original_exact:
                from benchmarks.score_precision import source_pair
                x,y,units=source_pair(Path('/tmp/metrictm-consensus-ref/R2454.tar.gz'),si,sj)
                rounding=0
            d=3*units//5
            t=perf_counter()
            inc,exc,_=single_anchor_curves(x/d,y/d,si*10007+sj)
            lo,hi,_=conditional_ranges(inc,exc,bins)
            mid=perf_counter()
            source_inc,source_exc,_,cert=verify_curves(x,y,inc,exc,d,si*10007+sj)
            L,H=recover_bounds(source_inc,source_exc,d,bins,lo,hi)
            verified=perf_counter()
            witness={}
            if np.any(np.array(L)>H):ans,n,dt='R',0,0.
            else:ans,n,dt,_=call(fn,x,y,d,d,a.cap,np.array(L,np.int64),np.array(H,np.int64),bins,rounding=rounding,witness=witness,adaptive=3 if a.joint else (2 if a.stationary else 1))
            w.writerow((si,sj,a.cap,ans,n,bins,' '.join(map(str,L)),' '.join(map(str,H)),mid-t,
                        verified-mid,dt,witness.get('weights',''),witness.get('quaternion',''),
                        witness.get('lower',''),json.dumps(cert,separators=(',',':')),units,rounding))
            f.flush()


if __name__=='__main__':main()
