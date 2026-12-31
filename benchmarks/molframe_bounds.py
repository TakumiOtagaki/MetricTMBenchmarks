"""Isolate MolFrame's grouping upper bound with shared RNA d and f64 coordinates."""
import csv
import ctypes as ct
import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from benchmarks.test_split import index, matching, SEED, rna_scale

HASH = 'bf7d6806a43f69fd46670b171f589c06275b389187cb0737d7b1c3d40d452f04'
ADAPTER = """
use std::mem::size_of;
fn usize_to_f64(n:usize)->f64 { n as f64 }
#[no_mangle]
pub unsafe extern "C" fn run(x:*const [f64;3],n:usize,l:usize,d:f64,out:*mut f64){
    let mut bound=TmBound::default();
    let mut k=0;
    for i in 0..n {
        for j in i+1..n {
            *out.add(k)=bound.bound(std::slice::from_raw_parts(x.add(i*l),l),
                    std::slice::from_raw_parts(x.add(j*l),l),d);
            k+=1;
        }
    }
}
"""

def build(root, tmp):
    src = (root/'crates/molframe-compare/src/alignment/tm_bound.rs').read_bytes()
    assert sha256(src).hexdigest() == HASH
    code = src.decode().replace('use crate::numeric::usize_to_f64;', ADAPTER)
    code = code.replace('use crate::superposed::tm_scale;', '').replace('f32','f64')
    code = code.replace('reference: &[[f64; 3]])','reference: &[[f64; 3]],scale:f64)')
    code = code.replace('let scale = tm_scale(length);','')
    code = code.replace('molframe_geom::distance(a, b)',
                        '((a[0]-b[0]).powi(2)+(a[1]-b[1]).powi(2)+(a[2]-b[2]).powi(2)).sqrt()')
    (tmp/'compare.rs').write_text(code)
    subprocess.run(['rustc','--edition=2021','-O','--crate-type=cdylib','compare.rs','-o','compare.so'],cwd=tmp,check=True)
    f = ct.CDLL(str(tmp/'compare.so')).run
    f.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_size_t,ct.c_double,ct.c_void_p]
    f.restype = None
    return f

def run(root,cache,out):
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        rust = build(root,Path(tmp))
    with gzip.open('results/full42/certified.csv.gz','rt') as f, (out/'counts.csv').open('w') as h:
        cert=csv.DictReader(f)
        writer=csv.writer(h,lineterminator='\n')
        writer.writerow('target L pairs positive both metric_only grouping_only neither_negative simple8 grouping_no_slack'.split())
        with open('results/full42-bench/summary.csv') as data:
            for row in csv.DictReader(data):
                t=row['target']
                xyz=np.ascontiguousarray(np.load(cache/(t+'.npy')),dtype=np.float64)
                n,l,_=xyz.shape
                i,j=np.triu_indices(n,1)
                d=rna_scale(l)
                g=np.empty(len(i))
                rust(xyz.ctypes.data,n,l,d,g.ctypes.data)
                _,lengths=index(xyz,SEED+int(t,36))
                m=np.empty_like(g)
                simple=np.empty_like(g)
                for start in range(0,len(i),512):
                    b=slice(start,start+512)
                    m[b]=matching(lengths,i[b],j[b],d,l)
                    z=((lengths[i[b]]-lengths[j[b]])/(2*d))**2
                    simple[b]=1-(z/(1+z)).sum(axis=2).max(axis=1)/l
                assert (m<=simple+1e-12).all()
                pos=np.empty(len(i),dtype=bool)
                for k,(a,b) in enumerate(zip(i,j)):
                    r=next(cert)
                    assert (r['target'],int(r['i']),int(r['j']))==(t,a,b) and r['decision'] in ('A','R')
                    pos[k]=r['decision']=='A'
                mm=m<.8-1e-10
                gg=g<.8
                assert not ((mm|gg)&pos).any() and mm.sum()==int(row['excluded'])
                writer.writerow([t,l,len(i),pos.sum(),(mm&gg).sum(),(mm&~gg).sum(),
                                 (gg&~mm).sum(),(~mm&~gg&~pos).sum(),(simple<.8-1e-10).sum(),
                                 (g-1e-4<.8-1e-10).sum()])
                h.flush()
        assert next(cert,None) is None

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
