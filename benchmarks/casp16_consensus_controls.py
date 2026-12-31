"""Compare threshold groups with RMSD and feasible-score medoids; check duplicated structures."""
import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.casp16_consensus import load_first
from benchmarks.consensus_bounds import graph_bounds
from benchmarks.test_split import fit


def proper_key(x):
    """Linear-size exact Gram signature for ordered integer traces modulo SE(3)."""
    v=np.asarray(x,dtype=object)-np.asarray(x[0],dtype=object)
    anchor=[]
    for vec in v:
        if not anchor:
            if any(vec):anchor.append(vec)
        elif len(anchor)==1:
            a=anchor[0]
            if any(a[(k+1)%3]*vec[(k+2)%3]-a[(k+2)%3]*vec[(k+1)%3] for k in range(3)):anchor.append(vec)
        else:
            a,b=anchor
            det=sum(vec[k]*(a[(k+1)%3]*b[(k+2)%3]-a[(k+2)%3]*b[(k+1)%3]) for k in range(3))
            if det:
                anchor.append(vec);break
    sign=0 if len(anchor)<3 else (1 if det>0 else -1)
    vals=[len(x),len(anchor),sign]
    for u in anchor:vals.extend(v@u)
    # Tuple equality retains the exact invariant, including the determinant sign.
    return tuple(map(int,vals))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','prefix','output'):p.add_argument(key,type=Path)
    a=p.parse_args();pool=defaultdict(dict);labels=defaultdict(list)
    with gzip.open(a.prefix.with_suffix('.pairs.csv.gz'),'rt') as f:
        for r in csv.DictReader(f):pool[r['target']][int(r['i']),int(r['j'])]=r
    with a.prefix.with_suffix('.models.csv').open() as f:
        for r in csv.DictReader(f):
            if r['status']=='included':labels[r['target']].append(r)
    with a.output.open('x') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow('target collapsed models clique possible_size clique_median pool_median score_medoid score_medoid_native rmsd_medoid rmsd_medoid_native'.split())
        for target,rows in sorted(labels.items()):
            kept,_=load_first(a.root/'submissions'/(target+'.tar.gz'))
            if [r[0] for r in kept]!=[r['model'] for r in rows]:raise ValueError('roster mismatch')
            coords=np.stack([r[2] for r in kept]);native=np.array([float(r['official_native']) for r in rows])
            signatures=[proper_key(z) for z in coords]
            unique=list(dict.fromkeys(signatures));ids={sig:i for i,sig in enumerate(signatures[::-1])}
            ixs=sorted(len(coords)-1-ids[sig] for sig in unique)
            for collapse,selected in [(0,list(range(len(coords)))),(1,ixs)]:
                n=len(selected);x=coords[selected]/10000.;L=x.shape[1];ii,jj=np.triu_indices(n,1)
                edges={};sums=np.zeros(n);sq=np.zeros(n)
                for k in range(0,len(ii),32):
                    i,j=ii[k:k+32],jj[k:k+32];z=fit(x[i],x[j],np.ones((1,L,1)))
                    rms=np.sqrt(((z-x[j])**2).sum(axis=2).mean(axis=1))
                    np.add.at(sq,i,rms);np.add.at(sq,j,rms)
                for i,j in zip(ii,jj):
                    rec=pool[target][selected[i],selected[j]]
                    edges[int(i),int(j)]=rec['label']
                    sums[i]+=float(rec['feasible_score']);sums[j]+=float(rec['feasible_score'])
                lo,hi=graph_bounds(edges,range(n),False)
                tm=selected[np.argmax(sums)];rm=selected[np.argmin(sq)]
                w.writerow([target,collapse,n,len(lo),len(hi),np.median(native[[selected[k] for k in lo]]),
                            np.median(native[selected]),rows[tm]['model'],native[tm],rows[rm]['model'],native[rm]])


if __name__=='__main__':main()
