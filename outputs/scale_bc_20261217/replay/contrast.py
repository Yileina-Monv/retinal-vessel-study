"""Counterfactual local signal strength on real sites, geometry and windows unchanged.

The intervention is always made on the native RGB *before* either forward
pass. The two readout locations are in the same crop. Replacing texture or a
directional residual does not reconstruct a real vessel-free counterfactual.
"""
from common import *
from real import sites,patches,read_center
import argparse

def residual(x,c,t,px,extent=1.,include_weight=False):
    n=x.shape[-1]
    ax=torch.arange(n,dtype=torch.float32,device=x.device)
    q=torch.stack(torch.meshgrid(ax,ax,indexing='xy'),2)[None]
    perp=torch.stack([-t[:,1],t[:,0]],1)
    vec=(q-c[:,None,None])/px
    z=(vec*perp[:,None,None]).sum(3)
    u=(vec*t[:,None,None]).sum(3)
    def w(r,m,s):
        y=((m+s-r.abs())/s).clamp(0,1)
        return y*y*(3-2*y)
    alpha=w(z,1.15,1.2)*w(u,4*extent,3*extent)
    def sample(side):
        a=q+px*(side-z)[:,:,:,None]*perp[:,None,None]
        return F.grid_sample(x,2*(a+.5)/n-1,padding_mode='border',align_corners=False)
    frac=(.5+z/6).clamp(0,1)[:,None]
    fill=sample(-3)*(1-frac)+sample(3)*frac
    signal=(x-fill)*alpha[:,None]
    return (signal,alpha[:,None]) if include_weight else signal

def variants(x,c,t,b,px):
    dx=residual(x,c,t,px)
    green=dx.new_tensor([0.,1.,0.])[None,:,None,None]
    yield 'original',x
    yield 'erase',x-dx
    yield 'half',x-.5*dx
    mean=x.new_tensor(NORM['mean'])[None,:,None,None]
    std=x.new_tensor(NORM['std'])[None,:,None,None]
    yield 'boost',torch.clamp(x+.5*dx,min=-mean/std,max=(1-mean)/std)
    yield 'erase_g',x-green*dx
    yield 'erase_rb',x-(1-green)*dx
    yield 'rotated',x-residual(x,c,torch.stack([-t[:,1],t[:,0]],1),px)
    yield 'offsite',x-residual(x,b,t,px)
    # Equal-radius, direction-independent smoothing as a second way to remove signal.
    n=x.shape[-1]
    ax=torch.arange(n,dtype=torch.float32,device='cuda')
    q=torch.stack(torch.meshgrid(ax,ax,indexing='xy'),2)
    d=((q[None]-c[:,None,None])/px).square().sum(-1).sqrt()
    w=((6-d)/2).clamp(0,1)[:,None]
    kernel=torch.arange(-10,11,dtype=torch.float32,device='cuda')
    hz=torch.softmax(-.5*(kernel/(2*px))**2,0).expand(3,1,1,-1)
    low=F.conv2d(F.conv2d(x,hz,padding=(0,10),groups=3),hz.transpose(2,3),padding=(10,0),groups=3)
    yield 'blur',x+(low-x)*w

@torch.inference_mode()
def run(tag,smoke=False):
    m=model(tag)
    scales={r['uid']:r['scale_px'] for r in cohort()}
    jobs=list(sites('near').items())
    if smoke:jobs=jobs[:3]
    start=time.monotonic();rows=[]
    for i,(uid,points) in enumerate(jobs,1):
        x=norm(rgb(uid))
        for j in range(0,len(points),6):
            ls=points[j:j+6];t,c,v=patches(x,ls)
            b=c+t.new_tensor([[p['bx']-p['cx'],p['by']-p['cy']] for p in ls])
            vals={}
            for key,image in variants(t,c,v,b,scales[uid]):
                for name,s in [('n',1.),('z',1.5)]:
                    with torch.autocast('cuda',dtype=torch.float16):z=m(up(image,s))
                    vals[key,name]=torch.stack([read_center(a,(org+.5)*s-.5)
                            for a in (z,z.float().sigmoid()) for org in (c,b)],1)
            arr=torch.stack(list(vals.values())).cpu().numpy()
            assert np.isfinite(arr).all()
            for (k,s),mat in zip(vals,arr):
                for p,(u,w,pt,pb) in zip(ls,mat):
                    rows.append(dict(uid=uid,tag=tag,domain=p['domain'],site=p['site'],arm=k,scale=s,
                                     target=u,background=w,gap=u-w,pt=pt,pb=pb,p_gap=pt-pb))
        if i in (1,len(jobs)) or i%20==0:status(start,i,len(jobs),'contrast',tag)
    if not smoke:table(DATA/f'contrast_{tag}.csv',rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    for tag in a.tags:run(tag,a.smoke)
