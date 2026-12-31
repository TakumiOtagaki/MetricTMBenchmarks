"""Test size-matched alternative voter sets using structural similarity alone."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.casp16_basepair_votes import overlap,read
from benchmarks.casp16_consensus import load_first
from benchmarks.test_split import fit


def controls(a):
    annotations=read(a.annotation/'edges.csv.gz')
    analyzed=read(a.annotation/'models.csv')
    pair_scores=read(a.results/'casp16_consensus.pairs.csv.gz')
    incumbent=read(a.results/'casp16_consensus_controls.csv')
    with a.output.open('x') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow('target voters n overlap_with_clique metric tp fp fn f1 representative member_names'.split())
        for target in sorted({r['target'] for r in analyzed}):
            kept,_=load_first(a.root/'submissions'/(target+'.tar.gz'))
            names=[r[0] for r in kept]
            hashes={r['model']:r['source_sha256'] for r in analyzed if r['target']==target and r['group']!='native' and int(r['evaluated'])}
            if {r[0]:r[1] for r in kept}!=hashes:raise ValueError('different all-atom roster')
            coords=np.asarray([r[2] for r in kept])/10000.
            n,L=coords.shape[:2]
            score=np.eye(n)
            for r in pair_scores:
                if r['target']==target:
                    i,j=int(r['i']),int(r['j'])
                    score[i,j]=score[j,i]=float(r['feasible_score'])
            rmsd=np.zeros((n,n))
            ii,jj=np.triu_indices(n,1)
            for k in range(0,len(ii),48):
                i,j=ii[k:k+48],jj[k:k+48]
                placed=fit(coords[i],coords[j],np.ones((1,L,1)))
                rmsd[i,j]=rmsd[j,i]=np.sqrt(np.square(placed-coords[j]).sum(axis=2).mean(axis=1))
            sc=int(np.argmax(score.sum(axis=1)));rm=int(np.argmin(rmsd.sum(axis=1)))
            old,=[r for r in incumbent if r['target']==target and r['collapsed']=='0']
            # Frozen medoids also specify how ties among duplicate traces were broken.
            old_sc,old_rm=names.index(old['score_medoid']),names.index(old['rmsd_medoid'])
            if abs(score[old_sc].sum()-score[sc].sum())>1e-9 or abs(rmsd[old_rm].sum()-rmsd[rm].sum())>1e-9:
                raise ValueError(('medoid replication failed',target,names[sc],names[rm],old))
            sc,rm=old_sc,old_rm
            group={r['model'] for r in analyzed if r['target']==target and r['group']=='1'}
            m=len(group)
            # Force the representative itself into a tied neighbourhood; use archive name for the remaining ties.
            sets=[('clique','',sorted(group)),('all','',names)]
            for label,center,dist in [('TM_medoid',sc,-score[sc]),('RMSD_medoid',rm,rmsd[rm])]:
                ordered=sorted((k for k in range(n) if k!=center),key=lambda k:(dist[k],names[k]))
                sets.append((label,names[center],[names[k] for k in [center,*ordered[:m-1]]]))
            for metric in ['canonical_cWW','other_typed','all_typed']:
                recs=[r for r in annotations if r['target']==target and
                      (metric=='all_typed' or (r['canonical_cww']=='1')==(metric=='canonical_cWW'))]
                features=sorted({(r['i'],r['j'],r['family']) for r in recs})
                supports={k:set() for k in ['experimental',*names]}
                for r in recs:supports[r['model']].add((r['i'],r['j'],r['family']))
                truth=np.array([p in supports['experimental'] for p in features],dtype=bool)
                for label,represent,members in sets:
                    called=np.array([2*sum(p in supports[k] for k in members)>len(members) for p in features],dtype=bool)
                    out.writerow([target,label,len(members),len(set(members)&group),metric,*overlap(truth,called),
                                  represent,' '.join(members)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','results','annotation','output'):p.add_argument(name,type=Path)
    controls(p.parse_args())
