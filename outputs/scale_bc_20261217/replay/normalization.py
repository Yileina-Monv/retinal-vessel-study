"""Repeat the same-window GroupNorm intervention on the full ring outcome."""
from common import *
from paired import run,read
from context import ALL,joint
import argparse

def variants(m,t,verify):
    z=up(t,1.5)
    n0,z0=m(t),m(z)
    yield 'n_free',read(n0)
    yield 'z_free',read(z0)
    if verify:
        r=joint(m,t,z,set())
        assert torch.equal(r[0],n0) and torch.equal(r[1],z0)
    enc={'E0','E1','E2','E3','B'}
    for label,stages,kind in [('tied',ALL,'both'),('mean',ALL,'mean'),('variance',ALL,'variance'),
                              ('enc',enc,'both'),('dec',ALL-enc,'both')]:
        n1,z1=joint(m,t,z,stages,kind)
        yield 'n_'+label,read(n1)
        yield 'z_'+label,read(z1)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    for t in a.tags:run('normalization',t,a.smoke,(416,variants))
