"""A finite, noncoplanar fixed-correspondence counterexample to single-start IRLS."""
import numpy as np

from benchmarks.test_split import fit, refinement, rna_scale, sites


def rings(radius, heights):
    return [(x,y,z) for z in heights for x,y in
            [(radius,0),(0,radius),(-radius,0),(0,-radius)]]


if __name__=='__main__':
    core = rings(10,range(-10,11))
    outliers = rings(100,(-3,-1,1,3))
    x=np.array(core+outliers,dtype=float)[None]
    y=x.copy()
    y[:,len(core):,:2]*=-1
    d=rna_scale(x.shape[1])
    initial=fit(x,y,np.ones((1,x.shape[1],1)))
    half_turn=x.copy()
    half_turn[:,:,:2]*=-1
    np.testing.assert_allclose(initial,half_turn,atol=1e-12)
    single=refinement(x,y,d,sites(initial,y,d))[0]
    witness=sites(x,y,d).mean()
    assert single<.8<witness
    print(f'L=100 d={d:.9f} single10={single:.9f} identity={witness:.9f}')
