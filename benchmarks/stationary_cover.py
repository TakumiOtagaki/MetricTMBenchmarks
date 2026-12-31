"""Query a TM-score cutoff using stationarity after exact source-coordinate rotations."""
from decimal import Decimal
from fractions import Fraction

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.casp16_relative import load_relative
from benchmarks.fractional_positive_audit import d_lower
from benchmarks.fractional_quantized import scale_upper
from benchmarks.md_common_quartet import matrix
from benchmarks.remaining_poses import poses
from benchmarks.rigid_quadratic import weighted_floor


def source_lattice(strings):
    """Return centered integer numerators and one common denominator per trace."""
    values=[Decimal(str(v)) for v in strings.flat]
    exponent=max([0]+[-v.as_tuple().exponent for v in values])
    unit=10**exponent
    integers=[]
    for v in values:
        scaled=Fraction(v)*unit
        if scaled.denominator!=1:
            raise ArithmeticError('invalid decimal lattice')
        integers.append(scaled.numerator)
    nums=np.asarray(integers,dtype=object).reshape(strings.shape)
    length=strings.shape[-2]
    return nums*length-nums.sum(axis=-2,keepdims=True),unit*length


def rotate_grid(centered,lattice,rot,units):
    """Keep all matrix products as integers and round only the final coordinates."""
    quat=tuple(map(int,np.rint(Rotation.from_matrix(rot).as_quat()*10**9)))
    den,mat=matrix(quat)
    top=units*(centered@mat)
    bot=lattice*den
    return np.asarray((2*top+bot)//(2*bot),dtype=np.int64)


class StationaryCover:
    def __init__(self,lib):
        self.fn=load_relative(lib)

    def query_pool(self,arrays,states,ii,jj,d,protein,nodes,depth,progress=None,scales=(5000,10000,25000,50000,100000)):
        coords=arrays['coords']
        n,L=coords.shape[:2]
        if not 2<=L<=1000:
            raise ValueError('unsupported trace length')
        centered,lattice=source_lattice(arrays['decimals'])
        orientation=Rotation.from_quat([3,5,7,19]).as_matrix()
        bases=[];reference=[]
        scale=max(u for u in scales if scale_upper(L,protein,u)<=10**6 and
                  u*np.max(np.linalg.norm(coords-coords.mean(axis=1,keepdims=True),axis=2))<9999998)
        for k in range(n):
            _,_,v=np.linalg.svd(coords[k]-coords[k].mean(axis=0),full_matrices=False)
            basis=v.T.copy()
            if np.linalg.det(basis)<0:
                basis[:,-1]*=-1
            bases.append(basis)
            reference.append(rotate_grid(centered[k],lattice,basis,scale))
        dlo=d_lower(L,protein,scale)
        dhi=scale_upper(L,protein,scale)
        removed=[];rotation_count=translation_count=0
        zero=np.zeros((L,3),dtype=np.int64)
        for k in np.flatnonzero(states==0):
            i,j=ii[k],jj[k]
            x,y=coords[i],coords[j]
            w=np.ones((1,L))
            for _ in range(12):
                r,t=poses(x,y,w)
                w=(1+np.square((x@r[0]+t[0]-y)/d).sum(axis=1)[None])**-2
            weights=np.rint(1024*w[0]).astype(np.int64)
            a=rotate_grid(centered[i],lattice,r[0]@bases[j]@orientation,scale)
            b=reference[j]
            stats=np.zeros(4,np.int64)
            floor=min(2**62,weighted_floor(a,b,weights))
            flag=self.fn(a,b,zero,L,dlo,dhi,nodes,depth,stats,4,5,weights,floor)
            if flag not in (0,1) or stats[2]!=0:
                raise ArithmeticError('invalid absolute stationary cover')
            rotation_count+=int(stats[0])
            translation_count+=int(stats[1])
            if flag:
                removed.append(k)
                if progress is not None:
                    progress('stationary', 0, 1)
        return removed,rotation_count,translation_count
