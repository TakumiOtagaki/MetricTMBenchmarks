"""Extract source decimal grids for the independent full-batch certificate replay."""
import argparse
import csv
import hashlib
import re
import tarfile
from decimal import Decimal
from pathlib import Path

import numpy as np

from benchmarks.fractional_pilot import DEST,groups
from benchmarks.fractional_audit import rounded_coordinate

SCALES=(10000,1000000)
ARCHIVE_SHA={
    'R2454':'aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685',
    'T1284':'8538c621368396c6ec9602430290afc5765b1938f1b3ab14f9ce7e3af31a9ab8',
}


def check_archive(tag,path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            digest.update(chunk)
    if digest.hexdigest()!=ARCHIVE_SHA[tag]:
        raise ValueError('source archive digest mismatch')
    return digest.hexdigest()


def grids(dec):
    # Check before casting, so the integer verification kernels' range
    # assumptions are explicit for every observed coordinate.
    vals=[[Decimal(t) for t in row] for row in dec]
    if any(abs(v)>500 for row in vals for v in row):
        raise ValueError('coordinate exceeds 500 Angstrom arithmetic bound')
    return tuple(np.asarray([[rounded_coordinate(v,q) for v in row] for row in vals],dtype=np.int64)
                 for q in SCALES)


def archived_decimals(tag, archive, wanted):
    """Yield source model identifiers and ordered decimal C3-prime or C-alpha rows."""
    from benchmarks.cif_trace import read_trace
    if tag not in ARCHIVE_SHA:
        raise ValueError('unknown target')
    check_archive(tag,archive)
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            if tag == 'R2454':
                hit = re.fullmatch(r'R2454_all_cifs/Model_(\d+)_[^/]+\.cif',member.name)
                if not hit:
                    continue
                key = str(int(hit[1]))
            else:
                key = member.name
            if key not in wanted:
                continue
            raw = tar.extractfile(member).read()
            if tag == 'R2454':
                _,dec,coords = read_trace(raw,'GGGCCAUGGGAUGGGAUCUGGG')
                if coords is None:
                    raise ValueError('invalid C3-prime trace')
            else:
                dec = [[line[start:start+8].strip().decode() for start in (30,38,46)]
                       for line in raw.splitlines()
                       if line.startswith(b'ATOM  ') and line[12:16].strip()==b'CA']
            yield key,dec


def run(cache,raw,save,dest):
    from benchmarks.cif_trace import read_trace
    save.mkdir(parents=True,exist_ok=True)
    if cache.is_dir():
        for t,rows in groups().items():
            seq=''.join(v.strip() for v in (raw/(t+'.fasta')).read_text().splitlines() if not v.startswith('>'))
            data=[]
            for r in rows:
                h=r['sha256']
                f=(cache/(h+'.cif')).read_bytes()
                if hashlib.sha256(f).hexdigest()!=h:
                    raise ValueError('digest mismatch')
                _,dec,c=read_trace(f,seq)
                np.testing.assert_array_equal(c,np.load(cache/(h+'.npy')))
                data.append(grids(dec))
            a,b=map(np.stack,zip(*data))
            np.savez_compressed(save/(t+'.npz'),coarse=a,fine=b)
        return
    tag=cache.stem
    with (dest/(tag+'_roster.csv')).open() as f:
        roster={r['archive_identifier']:(int(r['local_index']),int(r['cache_index'])) for r in csv.DictReader(f)}
    with np.load(cache) as f:
        x=f['coords']
    data={}
    for key, dec in archived_decimals(tag, raw, roster):
        ix, pos = roster[key]
        if ix in data:
            raise ValueError('duplicate original model')
        np.testing.assert_array_equal(np.asarray(dec,dtype=float),x[pos])
        data[ix] = grids(dec)
    if set(data)!=set(range(1000)):
        raise ValueError('missing original models')
    a,b=map(np.stack,zip(*(data[k] for k in range(1000))))
    np.savez_compressed(save/(tag+'.npz'),coarse=a,fine=b)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('raw',type=Path)
    p.add_argument('save',type=Path)
    p.add_argument('--result-dir',type=Path,default=DEST)
    a=p.parse_args()
    run(a.cache,a.raw,a.save,a.result_dir)
