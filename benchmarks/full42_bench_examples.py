"""Replay the two published examples without running the rest of the benchmark."""
import csv
import ctypes as ct
import sys
from pathlib import Path
import numpy as np
from benchmarks.test_split import fit, sites, rna_scale


def replay(cache,lib):
    folder = Path('results/full42-bench')
    with open(folder/'example-models.csv') as f:
        models = {(r['target'],r['id']):r for r in csv.DictReader(f)}
    with open('results/full42/models.csv') as f:
        matched = [r for r in csv.DictReader(f) if (r['target'],r['id']) in models]
    assert len(models)==len(matched)==4
    for r in matched:
        model = models[r['target'],r['id']]
        assert all(model[k]==v for k,v in r.items())
        assert model['method'].lower() in r['member'].split('/')
        assert 'seed_'+model['seed'] in r['member'].split('/')
        assert r['member'].endswith('_sample_'+model['sample']+'.cif')
    arr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    us = ct.CDLL(str(lib.resolve())).motion
    us.argtypes = [arr,arr,ct.c_int,ct.c_double,arr]
    us.restype = ct.c_double
    with open(folder/'examples.csv') as f:
        for r in csv.DictReader(f):
            t = r['target']
            xyz = np.load(cache/(t+'.npy'))
            x,y = xyz[[int(r['i'])]],xyz[[int(r['j'])]]
            n = x.shape[1]
            d = rna_scale(n)
            if r['start']=='Kabsch':
                z = fit(x,y,np.ones((1,n,1)))
            else:
                z = np.empty_like(x)
                score = us(x,y,n,d,z)
                np.testing.assert_allclose(score,float(r['k0']),rtol=0,atol=1e-10)
            scores = []
            for step in range(11):
                if step:
                    z = fit(x,y,q[:,:,None]**2)
                q = sites(z,y,d)
                scores.append(float(q.mean()))
            np.testing.assert_allclose(scores,[float(r[f'k{k}']) for k in range(11)],rtol=0,atol=1e-10)
            print(t,r['i'],r['j'],r['start'],scores)


if __name__=='__main__':
    replay(*map(Path,sys.argv[1:]))
