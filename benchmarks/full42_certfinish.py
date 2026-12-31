"""Try an exact rational witness before a more finely quantized stationary cover."""
from fractions import Fraction
from time import process_time
import numpy as np
from scipy.spatial.transform import Rotation
from benchmarks.md_common_quartet import matrix
from benchmarks.remaining_poses import explore,rna_scale
from benchmarks.stationary_cover import StationaryCover
from benchmarks.fractional_positive_audit import d_lower

def finish(work,t,i,j):
    z=np.load(work/'cache'/(t+'.npy'))[[i,j]]
    dec=np.load(work/'cache'/(t+'.npz'))['decimal'][[i,j]]
    solver=StationaryCover(work/'stationary.so')
    start=process_time()
    n=z.shape[1]
    d=rna_scale(n)
    _,r,tr,_,_=explore(z[0],z[1],d,np.random.default_rng(0),256,128,1)
    unit=10**12
    q=tuple(map(int,np.rint(Rotation.from_matrix(r).as_quat()*unit)))
    shift=tuple(map(int,np.rint(tr*unit)))
    den,mat=matrix(q)
    assert den>0
    x,y=np.vectorize(lambda s:Fraction(str(s)),otypes=[object])(dec)
    delta=(x@mat)/den+np.array([Fraction(v,unit) for v in shift])-y
    d2=Fraction(d_lower(n,False,unit),unit)**2
    lower=sum(d2/(d2+v) for v in (delta**2).sum(axis=1))/n
    if lower>=Fraction(4,5):
        return ['A','rational_pose'],[t,i,j,process_time()-start,*q,*shift,float(lower),0,0]
    arrays={'coords':z,'decimals':dec}
    removed,a,b=solver.query_pool(arrays,np.array([0]),[0],[1],d,False,1000000,25,
                                      scales=range(100000,1000001,100000))
    assert removed==[0]
    return ['R','fine_stationary'],[t,i,j,process_time()-start,*q,*shift,float(lower),a,b]
