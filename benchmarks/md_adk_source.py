"""Read AdK-DIMS C-alpha coordinates directly from the deposited PSF and DCD bytes."""
import hashlib
from pathlib import Path
import struct

import numpy as np


DYADIC=1<<44


def direct_trace(folder,cache=None):
    psf=folder/'test-adk.psf'
    dcd=folder/'test-adk.dcd'
    expected=('96cec916c4b5b19a7acb91bd1e672fb9c8b032aee1e7f0868a50655902c9b5b8',
              '859a5bd9e7de45a0f2401f7971c5ffc296168e7c23f6f65382bde7c1686c19f1')
    if [hashlib.sha256(path.read_bytes()).hexdigest() for path in (psf,dcd)]!=list(expected):
        raise ValueError('AdK test fixture checksum differs')
    lines=psf.read_text().splitlines()
    line=next(k for k,r in enumerate(lines) if '!NATOM' in r)
    natoms=int(lines[line].split()[0])
    ca=[(int(r[0])-1,int(r[2])) for r in (s.split() for s in lines[line+1:line+1+natoms]) if r[4]=='CA']
    if [b for _,b in ca]!=list(range(1,215)) or natoms!=3341:
        raise ValueError('Unexpected C-alpha roster')
    indices=np.array([a for a,_ in ca])
    def record(file):
        size=file.read(4)
        if not size:
            return None
        n=struct.unpack('<I',size)[0]
        data=file.read(n)
        if len(data)!=n or file.read(4)!=size:
            raise ValueError('Incomplete DCD record')
        return data
    frames=[]
    with dcd.open('rb') as f:
        header=record(f)
        if len(header)!=84 or header[:4]!=b'CORD':
            raise ValueError('Unexpected coordinate header')
        nominal=struct.unpack_from('<i',header,4)[0]
        record(f)
        if struct.unpack('<i',record(f))[0]!=natoms:
            raise ValueError('DCD/PSF atom counts disagree')
        while True:
            x=record(f)
            if x is None:
                break
            block=[x,record(f),record(f)]
            if any(len(b)!=4*natoms for b in block):
                raise ValueError('Unexpected coordinate or unit-cell record')
            frames.append(np.stack([np.frombuffer(b,dtype='<f4')[indices] for b in block],axis=1))
    raw=np.stack(frames)
    if hashlib.sha256(raw.astype('<f4').tobytes()).hexdigest() != 'cc4dae56f8bebea32b96e524f5702feab8a0f775e040d01ec73879a96a5606dd':
        raise ArithmeticError('C-alpha coordinates differ from the archived source digest')
    if cache is not None:
        with np.load(cache) as z:
            cached=z['coords']
            if cached.dtype!=np.float32 or cached.shape!=raw.shape or raw.astype('<f4').tobytes()!=cached.astype('<f4').tobytes():
                raise ArithmeticError('MDAnalysis and direct DCD decoding differ at the coordinate bit level')
            np.testing.assert_array_equal(z['resids'],np.arange(1,215))
    if raw.shape!=(98,214,3):
        raise ValueError('The distributed DCD should contain 98 complete records')
    coords=raw.astype(float)
    grid=np.rint(coords*DYADIC).astype(np.int64)
    np.testing.assert_array_equal(grid.astype(float)/DYADIC,coords)
    return coords,grid.astype(object),dict(header_frame_count=nominal,complete_frames=len(raw),
               atoms=natoms,sites=len(indices),source_dyadic_scale=DYADIC,
               PSF_sha256=expected[0],DCD_sha256=expected[1],
               c_alpha_sha256=hashlib.sha256(raw.astype('<f4').tobytes()).hexdigest())


def scale_interval(unit):
    # d=(31/25)*cuberoot(214-15) - 9/5, in angstrom.
    left,right=0,20*unit
    target=(31*unit)**3*199
    while left+1<right:
        mid=(left+right)//2
        if (25*mid+45*unit)**3<=target:
            left=mid
        else:
            right=mid
    if not (25*left+45*unit)**3<=target<(25*right+45*unit)**3:
        raise ArithmeticError('Invalid enclosure of the protein scale')
    return left,right
