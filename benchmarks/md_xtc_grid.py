"""Recover integer coordinates before XTC's final floating-point length scaling."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import MDAnalysis as mda
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
import numpy as np

from benchmarks.md_prepare import SOURCES, backbone, file_digest


def recover(folder,output,manifest):
    data=SOURCES['gcaa']
    top,xtc=[folder/data[k] for k in ('top','traj')]
    for path,md5 in zip((top,xtc),data['hashes']):
        if file_digest(path,'md5')!=md5:
            raise ValueError('Source checksum mismatch')
    source=bytearray(xtc.read_bytes())
    pos=count=maximum=0
    while pos<len(source):
        magic,natoms=struct.unpack_from('>2i',source,pos)
        n,precision=struct.unpack_from('>if',source,pos+52)
        if magic!=1995 or n!=natoms or n!=170 or precision!=10000.:
            raise ValueError('Unexpected compressed XTC frame header')
        lower=struct.unpack_from('>3i',source,pos+60)
        upper=struct.unpack_from('>3i',source,pos+72)
        maximum=max(maximum,*map(abs,lower),*map(abs,upper))
        size,=struct.unpack_from('>i',source,pos+88)
        if size<=0:
            raise ValueError('Unexpected XTC payload size')
        # In xdrfile_decompress_coord_float the packed integer is decoded
        # independently of precision, then multiplied by (1 / precision).
        # Precision 1 exposes the raw integer without altering the payload.
        struct.pack_into('>f',source,pos+56,1.)
        pos+=92+((size+3)//4)*4
        count+=1
    if pos!=len(source) or count!=28560 or maximum>=2**24:
        raise ValueError('Truncated stream or a packed integer not exactly representable in float32')
    u=mda.Universe(str(top))
    path,local=backbone(u.residues,'rna')
    sites=path[local]
    recovered=np.empty((count,len(sites),3),dtype=np.int64)
    with TemporaryDirectory() as tmp:
        modified=Path(tmp)/'unit-precision.xtc'
        modified.write_bytes(source)
        with XTCFile(str(modified)) as frames:
            for i,frame in enumerate(frames):
                points=frame.x[sites]
                if not np.array_equal(points,points.astype(np.int64)) or np.abs(points).max()>maximum:
                    raise ValueError('Decoded values are not integers within the header range')
                recovered[i]=points
        if i+1!=count:
            raise ValueError('Frame count mismatch after integer decode')
    np.savez_compressed(output,xyz_milli=recovered)
    result=dict(xtc_md5=data['hashes'][1],frames=count,source_precision_per_nm=10000,
                integer_units_per_angstrom=1000,max_abs_header_coordinate=maximum,
                selected_integer_sha256=hashlib.sha256(recovered.astype('<i8').tobytes()).hexdigest())
    manifest.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','output','manifest'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    recover(args.folder,args.output,args.manifest)
