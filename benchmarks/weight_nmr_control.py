"""Source-conservative transfer of the anchored score bounds to three NMR controls."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmarks.anchor_envelope import conditional_ranges,single_anchor_curves
from benchmarks.anchor_source import recover_bounds,verify_curves
from benchmarks.fractional_quantized import scale_upper
from benchmarks.weight_curvature import solve


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--cap',type=int,default=1000)
    args=p.parse_args()
    options=[('1I3X',2,11,'/tmp/metrictm-nmr42-fine.npz',[200000]),
             ('2QH2',1,2,'/tmp/metrictm-nmr-holdout.npz',[200200,200300]),
             ('2GV4',9,13,'/tmp/metrictm-nmr-holdout.npz',[])]
    conditional_ranges(np.zeros((2,2)),np.zeros((2,2)),4)
    with args.out.open('x',newline='') as out:
        wr=csv.writer(out,lineterminator='\n')
        wr.writerow(['target','a','b','n','d_ticks','units','bins','anchor_rejected','cover_rejected',
                     'nodes','pending','curves_s','source_s','search_s','lo','hi','include','exclude'])
        for target,a,b,path,scales in options:
            with np.load(path) as arc:
                ids=arc[target+'_models']
                u=arc[target+'_medium'][np.flatnonzero(ids==a)[0]]
                v=arc[target+'_medium'][np.flatnonzero(ids==b)[0]]
            n=len(u)
            bins=512
            if not scales:scales=[scale_upper(n,False,100000)]
            d0=scales[0]
            seed=79+1009*a+b
            tick=perf_counter()
            inc,exc,_=single_anchor_curves(u/d0,v/d0,seed)
            curve_s=perf_counter()-tick
            tick=perf_counter()
            hi,ex,_,saved=verify_curves(u,v,inc,exc,d0,seed)
            source_s=perf_counter()-tick
            for d in scales:
                start=perf_counter()
                lo0,hi0,ub=conditional_ranges(inc*(d0/d)**2,exc*(d0/d)**2,bins)
                lo,up=recover_bounds(hi,ex,d,bins,lo0,hi0)
                anchor=any(l>h for l,h in zip(lo,up))
                neg=nodes=pending=0
                if not anchor:
                    neg,nodes,_,pending,_=solve(u,v,d,1,lo,up,bins,args.cap)
                wr.writerow([target,a,b,n,d,100000,bins,int(anchor),int(neg),nodes,pending,curve_s,source_s,
                             perf_counter()-start,' '.join(map(str,lo)),' '.join(map(str,up)),
                             json.dumps(saved[0],separators=(',',':')),json.dumps(saved[1],separators=(',',':'))])
                out.flush()


if __name__=='__main__':
    main()
