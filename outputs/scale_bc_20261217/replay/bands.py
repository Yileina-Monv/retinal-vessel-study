"""Separate information in shared cosine modes from the extra spatial band.

Square grids cover the same window. On the 1.5x grid Z write H = Z - U D Z.
D keeps the first native modes on each axis and U evaluates those modes at
the new pixel centres. D U is the identity. There is no training or threshold fit.
"""
from common import *
from paired import read,tail,run
from functools import lru_cache
import argparse
KEYS=['E0','E1','E2','E3','B']

@lru_cache(maxsize=16)
def matrices(n,m,device):
    assert 2*m==3*n
    # Mirrors at the edges. Normalise samples by grid length, so a constant
    # field stays constant. Construct in FP64, run the spatial products in FP32.
    def basis(size):
        q=np.arange(n,dtype=float)
        c=np.sqrt(2.)*np.cos(np.pi*(np.arange(size,dtype=float)[:,None]+.5)*q/size)
        c[:,0]=1.
        return c
    u=basis(m)@basis(n).T/n
    d=u.T*(n/m)
    np.testing.assert_allclose(d@u,np.eye(n),rtol=0,atol=1e-11)
    np.testing.assert_allclose(u.sum(1),1.,atol=1e-11,rtol=0)
    return tuple(torch.tensor(k,dtype=torch.float32,device=device) for k in (u,d))

def bands(y,z,verify=False):
    with torch.autocast('cuda',enabled=False):
        u,d=matrices(y.shape[-1],z.shape[-1],y.device)
        def project(a,t):
            return a@(t@a.T)
        x=y.float();g=z.float()
        lifted=project(u,x)
        small=project(d,g)
        low=project(u,small)
        high=g-low
        if verify:
            err=(project(d,lifted)-x).abs().max().item()
            residual=project(d,high).abs().max().item()
            # Orthogonal bands in the actual spatial coordinates.
            ratio=((low*high).sum().abs()/g.square().sum().clamp_min(1e-9)).item()
            assert max(err,residual)<2e-4 and ratio<1e-5,(err,residual,ratio)
            print('DCT',len(d),len(u),'inverse, leakage, relative cross term',err,residual,ratio,flush=True)
        out={'common':low,'native':lifted,'detail':lifted+high,'small':small}
        if len(d)==52:
            out.update(half=low+.5*high,invert=low-high,positive=low.clamp_min(0),nativepos=lifted.clamp_min(0))
        return {k:v.to(y.dtype) for k,v in out.items()}

def encode(m,x):
    out={}
    for i,key in enumerate(KEYS):
        x=m.encoders[i](x)
        out[key]=x
        if i<4:x=F.max_pool2d(x,2)
    return out

def conditions(m,t,check,e3=False):
    src=encode(m,t);dst=encode(m,up(t,1.5))
    def head(a):return tail(m,a,'B')
    if check:
        assert torch.equal(head(src),m(t))
        assert torch.equal(head(dst),m(up(t,1.5)))
    yield 'n_base',read(head(src))
    yield 'z_base',read(head(dst))
    saved={}
    for k in (['E3'] if e3 else KEYS):
        saved[k]=bands(src[k],dst[k],check)
    for group in (['E3'] if e3 else KEYS+['all','E13']):
        focus=[group] if group in KEYS else KEYS if group=='all' else ['E1','E3']
        variants=['small','native','common','detail']
        if group=='E3':variants+=['positive','nativepos','half','invert']
        for name in variants:
            old=src if name=='small' else dst
            a={**old,**{k:saved[k][name] for k in focus}}
            yield group+'_'+name,read(head(a))
def summarize():
    from stats import available,Results
    z=Results()
    for tag,df in available('bands_e3' if any(available('bands_e3')) else 'bands'):
        for ds,g in df.groupby('domain'):
            for k in ['D1','D0','auc','D1_5','D1_30','fixed_D1','center_z','tail_z']:
                unit='logit' if k.endswith('_z') else 'pp'
                s=1 if unit=='logit' else 100
                v=g.pivot(index='uid',columns='arm',values=k)
                n=v.n_base;t=v.z_base
                for key in KEYS+['all','E13']:
                    if key+'_common' not in v:continue
                    f=lambda a:v[key+'_'+a]
                    z.set(tag,ds,k+'_'+key,unit)
                    u=f('native');l=f('common');h=f('detail')
                    z.put('gain',t,s,n)
                    z.put('total',t,s,u)
                    z.put('send_to_n',f('small'),s,n)
                    z.put('extra_only',h,s,u)
                    z.put('extra_remove',t,s,l)
                    z.put('common_only',l,s,u)
                    z.put('common_remove',t,s,h)
                    z.put('extra',.5*(h-u+t-l),s)
                    z.put('common',.5*(l-u+t-h),s)
                    z.put('extra_vs_common',h,s,l)
                    z.put('interaction',t-l,s,h-u)
                    z.put('without_extra_gain',l,s,n)
                    z.put('lift_vs_native',u,s,n)
                    if key=='E3':
                        z.put('half_loss',t,s,f('half'))
                        z.put('inverted_loss',t,s,f('invert'))
                        z.put('positive_loss',t,s,f('positive'))
                        z.put('clamped_common',f('positive'),s,f('nativepos'))
    z.save('bands')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--summary',action='store_true')
    ap.add_argument('--e3',action='store_true')
    ap.add_argument('--minutes',type=float)
    a=ap.parse_args()
    deadline=time.monotonic()+a.minutes*60 if a.minutes else None
    torch.backends.cuda.matmul.allow_tf32=False
    if not a.summary:
        from functools import partial
        for tag in a.tags:
            if run('bands_e3' if a.e3 else 'bands',tag,a.smoke,(416,partial(conditions,e3=a.e3)),deadline) is False:break
    if not a.smoke:summarize()
