"""Run the same six score-box tests as Figure 4 on the Table 2 panel."""
import csv, io, sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from benchmarks.gap_trace import load_kernel, run_pair, PREC, GRID

def load(work):
    global kernel, panel
    kernel=load_kernel(work/'kernel.so', True)
    panel={}
    for path in sorted((work/'cache').glob('*.npy')):
        target=path.stem
        dec=np.load(path)
        assert len(dec)==30
        n=dec.shape[1]
        coords=[Fraction(str(v))*PREC for v in dec.flat]
        assert all(v.denominator==1 for v in coords)
        source=np.array([int(v) for v in coords],object).reshape(dec.shape)
        grid=np.array([round(v*GRID/PREC) for v in coords],np.int64).reshape(dec.shape)
        sets=[np.random.default_rng(k+int(target,36)).permutation(n) for k in range(8)]
        panel[target]=(source,grid,sets)
    assert len(panel)==42

def row(job):
    target,i,j=job
    source,grid,sets=panel[target]
    out=io.StringIO()
    run_pair(kernel,source[[i,j]],grid[[i,j]],target,i,j,sets,csv.writer(out))
    rows=list(csv.reader(io.StringIO(out.getvalue())))
    assert rows[2][4]=='RK10' and len(rows)==10
    return [target,i,j,len(source[0]),rows[0][6],rows[2][6],rows[-1][6],rows[-1][7],
            max(int(r[11]) for r in rows),rows[-1][15]]

if __name__=='__main__':
    work=Path(sys.argv[1])
    shard,total,processes=map(int,sys.argv[2:])
    load(work)
    jobs=[(t,i,j) for i,j in combinations(range(30),2) for t in panel]
    jobs.sort(key=lambda j:-len(panel[j[0]][0][0]))
    path=work/'rows'/f'{shard:03}.csv'
    with get_context('fork').Pool(processes) as pool,path.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('target i j L K RK B U raw five'.split())
        for k,r in enumerate(pool.imap_unordered(row,jobs[shard::total])):
            w.writerow(r)
            if k%50==0: f.flush()
