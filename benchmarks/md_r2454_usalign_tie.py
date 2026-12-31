"""Bound the score at both ten-decimal US-align output matrices for the printed .80000 tie."""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import gzip
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.md_r2454_usalign_recall import SEQUENCE,align


def run(a):
    with np.load(a.source) as f:ids=list(f['model_id']);raw=f['raw_decimal'];unit=f['raw_unit']
    with gzip.open(a.folder/'usalign_reference_poses.csv.gz','rt') as f:
        ties={(int(r['archive_i']),int(r['archive_j'])) for r in csv.DictReader(f) if int(r['reported_1e5'])==80000}
    if len(ties)!=1:raise ValueError('Unexpected tie roster')
    pair,=ties
    with (a.folder/'usalign_tie_enclosure.csv').open('w') as f,tempfile.TemporaryDirectory() as tmp:
        w=csv.writer(f,lineterminator='\n');w.writerow('moving_id fixed_id printed_score source_sandwich_low_floor15 source_sandwich_high_ceil15 matrix_score_floor15 per_score_error_ceil15 error_num error_den matrix_rows_t_u'.split())
        rows={}
        for member in pair:
            i=ids.index(member)
            if unit[i]!=1000:raise ValueError('PDB input loses source precision')
            x=raw[i];rows[member]=x
            with (Path(tmp)/f'{member}.pdb').open('w') as out:
                for k,(res,(xx,yy,zz)) in enumerate(zip(SEQUENCE,x),1):
                    out.write(f"ATOM  {k:5d}  C3' {res:>3} A{k:4d}    {xx/1000:8.3f}{yy/1000:8.3f}{zz/1000:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
                out.write('END\n')
        for u,v in [pair,pair[::-1]]:
            path=Path(tmp)/'matrix'
            printed,_,_=align(a.binary.resolve(),Path(tmp)/f'{u}.pdb',Path(tmp)/f'{v}.pdb',path)
            texts=[s.split()[1:] for s in path.read_text().splitlines() if s.split() and s.split()[0] in ['0','1','2']]
            if len(texts)!=3 or any(len(s.split('.')[1])!=10 for row in texts for s in row):raise ValueError('Expected ten decimal places')
            mat=np.array([[int(Decimal(s)*10**10) for s in r] for r in texts],dtype=object)
            x,y=rows[u].astype(object),rows[v].astype(object)
            residual=x@mat[:,1:].T + 1000*mat[:,0] - y*10**10
            norm=9*(1000*10**10)**2
            value=sum(Fraction(norm,norm+25*int(e@e)) for e in residual)/22
            # A whole last decimal place covers rounding-to-nearest or truncation. In one
            # output coordinate the maximum deviation is epsilon*(1+sum(abs(x_ik))).
            # Multiplication by sqrt(3) for three axes cancels the sqrt(3) in the
            # Lipschitz constant 9/(8*sqrt(3)*d) of the radial TM kernel.
            error=Fraction(15,8*10**10)*(1+Fraction(int(abs(x).sum()),1000*22))
            hi=value+error;lo=value-error;scale=10**15
            ceil=lambda q:-((-q.numerator*scale)//q.denominator)
            if hi>=Fraction(4,5):raise ArithmeticError('Matrix precision prevents a strict .80 comparison')
            w.writerow((u,v,str(Fraction(printed,10**5)),int(scale*lo),ceil(hi),int(scale*value),ceil(error),error.numerator,error.denominator,
                        ' | '.join(' '.join(r) for r in texts)))
            print(u,v,float(lo),float(hi),float(error),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','binary','folder'):p.add_argument(k,type=Path)
    run(p.parse_args())
