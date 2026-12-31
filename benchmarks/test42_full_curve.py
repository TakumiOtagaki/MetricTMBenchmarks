"""Transfer the complete-cardinality residual bounds to short RNA3D-decoy survivors."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.compact_trimmed import compact,expand
from benchmarks.fractional_audit import scale_upper
from benchmarks.full_trimmed_audit import verify_one
from benchmarks.full_trimmed_curve import full_curve
from benchmarks.prefix_branch import classify
from benchmarks.prefix_source import prefix_converse,prefix_exclusion
from benchmarks.trimmed_envelope import envelope_loss,trim_only


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('input',type=Path)
    p.add_argument('--lower-length',type=int,default=1)
    p.add_argument('--upper-length',type=int,default=24)
    p.add_argument('--grids',type=Path,default=Path('/tmp/mt-frac-grids'))
    p.add_argument('--cache',type=Path,default=Path('/tmp/metrictm-test42'))
    p.add_argument('--replay',action='store_true')
    args=p.parse_args()
    csv.field_size_limit(32*1024*1024)
    with gzip.open(args.input,'rt') as src:
        selected={}
        for r in csv.DictReader(src):
            if not args.replay and (float(r['both'])<.8 or not args.lower_length<=int(r['length'])<=args.upper_length):
                continue
            selected.setdefault(r['target'],[]).append(r)
    hashes={}
    with Path('results/test42/manifest.csv').open() as f:
        for r in csv.DictReader(f):
            if r['status']=='ok':
                hashes.setdefault(r['target'],[]).append(r['sha256'])
    with gzip.open(args.out,'xt',newline='') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['target','i','j','length','mode','source_status','envelope_upper','single_upper',
                         'float_prefix','actual_pose','svds','curve_s','audit_s','proof'])
        for target,rows in selected.items():
            with np.load(args.grids/(target+'.npz')) as arc:
                fine,coarse=arc['fine'],arc['coarse']
            for i,h in enumerate(hashes[target]):
                np.testing.assert_array_equal(coarse[i],np.load(args.cache/(h+'.grid.npy')))
            n=fine.shape[1]
            dhi=scale_upper(n)
            dlo=dhi if n<=29 else dhi-1
            for row in rows:
                i,j=int(row['i']),int(row['j'])
                x,y=fine[i],fine[j]
                seed=71+1009*i+j
                proof=json.loads(row['proof']) if args.replay else None
                tick=perf_counter()
                if args.replay:
                    e=None
                    eu,su,prefix,pose,svds,curve_s=[row[k] for k in (
                        'envelope_upper','single_upper','float_prefix','actual_pose','svds','curve_s')]
                    mode=row['mode']
                else:
                    e,_,svds,pose=full_curve(x/dhi,y/dhi,seed)
                    eu,su=1-envelope_loss(e)/n,1-trim_only(e)/n
                    low=np.maximum.accumulate(np.maximum(0,(e*10**8).astype(np.int64)))
                    prefix,_,_=classify(low,10**8,10000)
                    mode=('envelope' if min(eu,su)<.8 else
                          'prefix' if prefix=='reject' else 'converse')
                    curve_s=perf_counter()-tick
                tick=perf_counter()
                if proof is not None and mode in ['envelope','prefix']:
                    proof=expand(x,y,proof)
                if mode=='envelope':
                    num,den,_,record=verify_one(x,y,dhi,e,seed,proof)
                    outcome='reject' if 5*num<4*den else 'open'
                elif mode=='prefix':
                    outcome,_,record=prefix_exclusion(x,y,dhi,e,seed,proof)
                else:
                    outcome,_,record=prefix_converse(x,y,dlo,seed,proof)
                if not args.replay and mode in ['envelope','prefix']:
                    record=compact(record)
                if args.replay and row['source_status']!=outcome:
                    raise ArithmeticError('source replay mismatch')
                writer.writerow([target,i,j,n,mode,outcome,eu,su,prefix,pose,svds,curve_s,
                                 perf_counter()-tick,'' if args.replay else json.dumps(record,separators=(',',':'))])
                out.flush()


if __name__=='__main__':
    main()
