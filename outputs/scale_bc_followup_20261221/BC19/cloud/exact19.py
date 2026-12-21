"""Cross optical smoothing and input sampling within photograph, then change only network scale."""
from support import *
from paired import run
from gridded import back
from width import extract
from scipy.stats import spearmanr,rankdata
from stats import weights
from functools import lru_cache
import cv2
@lru_cache(maxsize=4)
def kernel(sig):
    h=math.ceil(4*sig)
    grid=torch.arange(-h,h+1,dtype=torch.float32,device='cuda')
    w=torch.softmax(-.5*(grid/sig)**2,dim=0)
    return h,w[None,None,None,:].repeat(3,1,1,1).contiguous()
def smooth(t,sig):
    if sig==0:return t
    with torch.autocast('cuda',enabled=False):
        h,w=kernel(sig)
        v=F.conv2d(F.pad(t.float(),(h,h,0,0),mode='reflect'),w,groups=3)
        z=F.conv2d(F.pad(v,(0,0,h,h),mode='reflect'),w.transpose(2,3),groups=3)
        return z
def branches(m,t,verify):
    n=t.shape[-1]
    assert n==384
    for k,sig in enumerate([0.,.8,1.6]):
        orig=smooth(t,sig)
        if verify:torch.testing.assert_close(smooth(torch.ones_like(t),sig),torch.ones_like(t),rtol=0,atol=1e-6)
        with torch.autocast('cuda',enabled=False):
            low=F.interpolate(orig.float(),size=(256,256),mode='bilinear',align_corners=False,antialias=True)
            via=up(low,1.5)
        for source,key in [(orig,'raw'),(via,'low')]:
            for s,v in [(1.,'n'),(1.5,'z')]:
                yield f'b{k}_{key}_{v}',back(m(up(source,s)),n)
        yield f'b{k}_direct_z',back(m(up(low,2.25)),n)
        if k==0:yield 'b0_raw_h',back(m(up(orig,2.25)),n)
from precision19 import get_cases
from paired import evaluate
def main():
    a,b,jobs=get_cases()
    m=model('I27')
    old_call=[]
    for rec in jobs:
        out,_=evaluate(m,'I27',rec,'sampler',False,(384,branches))
        for item in out:
            if item['arm'].startswith('b0_raw_'):
                item['arm']=item['arm'][-1]
                old_call.append(item)
    t=pd.DataFrame(old_call)
    write(t,RAW/'replay_sampler16.csv')
    for ref,u in [('prior',b),('fresh',a)]:
        d=t.merge(u,on=['uid','arm','domain'],suffixes=('','_ref'))
        assert len(d)==21
        print('16-condition previous implementation',ref,[(k,int(((d[k]-d[k+'_ref']).abs()>1e-8).sum())) for k in ['D0','D1','cut','peak_z']],flush=True)
if __name__=='__main__':main()