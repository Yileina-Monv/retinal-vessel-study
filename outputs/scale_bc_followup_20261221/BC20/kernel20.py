"""Controlled convolution offsets at ordinary zooms. No resampling of whole feature maps.
A shifted tap is bilinear. The control matches its per-axis interpolation variance around the old centroid."""
from bench import *
from bands import encode
from green19 import replace
from photo20 import pack20
from functools import lru_cache
STAGES=['all','early','deep','E3','E3skip','E3b']
METHODS=['change','sham','opposite']
def stencil(target,op):
    # Rows are the three spatial positions on an original axis. Columns are positions on -2..+2.
    p=np.arange(-2,3,dtype=float)
    d=abs(target-1)
    v=d*(1-d)
    radius={'change':target,'sham':1.,'opposite':2.-target,'identity':1.}[op]
    w=np.maximum(1-np.abs(np.outer([-1.,0.,1.],radius)-p[None]),0.)
    if op=='sham':
        w[0,:3]=w[2,2:]=[v/2,1-v,v/2]
    c=w@p
    var=(w*(p[None]-c[:,None])**2).sum(1)
    np.testing.assert_allclose(w.sum(1),1,atol=1.e-12)
    np.testing.assert_allclose(c,[-radius,0,radius],atol=1.e-12)
    np.testing.assert_allclose(var,[v,0,v] if op!='identity' else 0,atol=1.e-12)
    return w
def stencil_check():
    # Independent direct sampling on a toy field with zero boundaries.
    h,w=11,13
    y,x=torch.meshgrid(torch.arange(h,dtype=torch.float64),torch.arange(w,dtype=torch.float64),indexing='ij')
    a=torch.stack([torch.sin(x*3+y),torch.cos(x+y*y)],0).unsqueeze(0)
    k=torch.arange(3*2*3*3,dtype=torch.float64).sin().view(3,2,3,3)
    results={}
    for r in (1.5,2/3):
        for op in METHODS+['identity']:
            u=torch.from_numpy(stencil(r,op))
            mapped=torch.einsum('oiuv,ua,vb->oiab',k,u,u)
            ref=F.conv2d(a,mapped,padding=2)
            alt=torch.zeros_like(ref)
            for i,j in itertools.product(range(3),repeat=2):
                if op!='sham':
                    t={'change':r,'opposite':2.-r,'identity':1.}[op]
                    coords=torch.stack(((x+(j-1)*t+.5)*2/w-1,(y+(i-1)*t+.5)*2/h-1),-1)
                    sample=F.grid_sample(a,coords[None],align_corners=False)
                else:
                    pad=F.pad(a,(2,2,2,2))
                    sample=sum(u[i,p]*u[j,q]*pad[:,:,p:p+h,q:q+w] for p,q in itertools.product(range(5),repeat=2))
                alt+=torch.einsum('oi,bihw->bohw',k[:,:,i,j],sample)
            delta=float((ref-alt).abs().max())
            assert delta<1.e-11
            results[str(r)+'_'+op]=delta
    return results
@lru_cache(maxsize=8)
def weights20(m,scale,op):
    u=stencil(scale,op)
    with torch.autocast('cuda',enabled=False):
        transform=torch.tensor(u,dtype=torch.float32,device='cuda')
        weights={}
        for i,block in enumerate(m.encoders):
            for j in (0,3):
                conv=block[j]
                assert conv.groups==1 and conv.bias is None and conv.padding==conv.stride==conv.dilation==(1,1)
                assert conv.kernel_size==(3,3) and conv.padding_mode=='zeros'
                w=conv.weight.float().view(-1,3,3)
                y=transform.T@(w@transform)
                weights[i,j]=y.view(*conv.weight.shape[:2],5,5).contiguous()
        return weights
def altered(m,a,inputs,w,start,stop):
    # Network graph upstream of "start" is exactly reused. Only blocks [start,stop) are modified.
    state={};x=inputs
    for i,b in enumerate(m.encoders):
        key='B' if i==4 else 'E'+str(i)
        if i<start:x=a[key]
        elif i>=stop:x=b(x)
        else:
            for j in (0,3):
                x=F.conv2d(x,w[i,j],padding=2)
                x=b[j+2](b[j+1](x))
        state[key]=x
        if i!=4:x=F.max_pool2d(x,2)
    return state
def build(tag,row,ls,audit):
    def generator(m,t,check):
        if check:audit['direct_kernel_max']=max(stencil_check().values())
        for name,factor in [('h',1.5),('z',2/3)]:
            inp=up(t,STEPS[name])
            a=encode(m,inp)
            base=replace(m,a,a['E3'])
            if check:assert torch.equal(base,back(m(inp),SIDE))
            yield name+'_orig',base
            null=altered(m,a,inp,weights20(m,factor,'identity'),0,5)
            sham=replace(m,null,null['E3'])
            if check:
                error=(sham-base).abs()
                assert float(error.mean())<.002 and float(error.max())<.04,(float(error.mean()),float(error.max()))
                audit[name+'_zero_max']=float(error.max())
            yield name+'_zero',sham
            del null
            for op in METHODS:
                w=weights20(m,factor,op)
                for stage,start,stop in [('all',0,5),('early',0,2),('deep',2,5),('E3',3,4)]:
                    b=altered(m,a,inp,w,start,stop)
                    key=name+'_'+op+'_'
                    yield key+stage,replace(m,b,b['E3'])
                    if stage=='E3':
                        if check:assert all(torch.equal(a['E'+str(i)],b['E'+str(i)]) for i in range(3))
                        yield key+'E3skip',replace(m,a,b['E3'])
                        yield key+'E3b',replace(m,b,a['E3'])
                    del b
            del a,inp
    return SIDE,generator
def run(tag,smoke=False):
    key='kernel20'
    d=execute(tag,key,build,40,store_points=True,smoke=smoke)
    weights20.cache_clear()
    if not smoke:
        folder=ARCH/key/tag
        pack20(list(folder.glob('*.json'))+list(folder.glob('*.npz')),META,key+'_'+tag)
    print(stamp(),'GPU max',round(torch.cuda.max_memory_allocated()/1.e9,2),'GB')
if __name__=='__main__':
    if '--smoke' in sys.argv:run('I27',True)
    for tag in ALL if '--all' in sys.argv else [t for t in sys.argv if t in ALL]:run(tag)
    print(stamp(),'END kernel20')
