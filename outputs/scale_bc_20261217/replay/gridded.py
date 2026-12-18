"""Raster-level paired tests. The model and D1 score are shared with paired.py."""
from common import *
from paired import run
from lattice import pack,merge,run_grid,validate,factorial
import argparse

def back(y,side):
    # One fixed image-coordinate readout for every branch (average grouped
    # phase probabilities, area for a larger ordinary grid, linear for smaller).
    p=y.float().sigmoid()
    if p.shape[-1]<side:
        return F.interpolate(p,(side,side),mode='bilinear',align_corners=False)[:,0]
    if p.shape[-1]>side:p=F.interpolate(p,(side,side),mode='area')
    return p[:,0]

def density(m,t,verify):
    n=t.shape[-1]
    assert n==384
    small=F.interpolate(t.float(),(256,256),mode='bilinear',align_corners=False,antialias=True)
    for src,key,scales in [(t,'orig',[384,576,864]),(small,'low',[256,384,576,864])]:
        for k in scales:
            y=m(up(src,k/src.shape[-1]))
            yield key+str(k),back(y,n)
            if k>n:
                yield key+str(k)+'_center',F.interpolate(y.float().sigmoid(),(n,n),mode='bilinear',align_corners=False)[:,0]
    # Same final sampling, use 384 as intermediate (a different effective low-pass).
    yield 'low576_via384',back(m(up(up(small,1.5),1.5)),n)

def matched(m,t,verify):
    n=t.shape[-1];x=up(t,3)
    assert n%32==0
    if verify:validate(m,t,x,None)
    yield 'native',back(m(t),n)
    yield 'zoom',back(m(up(t,1.5)),n)
    for p in (3,2):
        y=merge(m(pack(x,p)),p)
        yield 'sep'+str(p),back(y,n)
        if p==3:
            yield 'unpacked_native',back(y[:,:,1::3,1::3],n)
    for arm,y in factorial(m,x):
        if verify and arm in ['G333','G322','G222']:
            assert torch.equal(y,run_grid(m,x,*map(int,arm[1:])))
        yield arm,back(y,n)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--modes',nargs='+',choices=['density','matched'],default=['density','matched'])
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    for k in a.modes:
        for tag in a.tags:run(k,tag,a.smoke,(384,density if k=='density' else matched))
