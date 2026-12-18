"""Context-only causal tests and shared GroupNorm statistics.

The operation shared() computes one set of GroupNorm moments per corresponding
pair, with equal scale weights even if the map sizes differ. It never pools
different images. The image at the second input is always a view of the same eye.
"""
from common import *
from real import sites,readouts,deform,read_center,pathways,shap_matrix
from paired import collect
import argparse
S=320
ALL=set('E0 E1 E2 E3 B D3 D2 D1 D0'.split())
def check_rf():
    # Reverse the maximal (bottleneck) route, kernel 3 twice per block,
    # 2x2/2 transpose convolution and 2x2/2 maxpool. GN treated as affine.
    radii=[]
    for x in range(16):
        lo=hi=x
        for _ in range(4):lo,hi=(lo-2)//2,(hi+2)//2
        lo-=2;hi+=2
        for _ in range(4):lo,hi=2*lo-2,2*hi+3
        radii.append(max(x-lo,hi-x))
    assert max(radii)==107

def shared(g,a,b,which):
    # Mean and variance across spatial positions and channels of one group.
    xs=[e.float().reshape(len(e),g.num_groups,-1) for e in (a,b)]
    (va,ma),(vb,mb)=[torch.var_mean(x,dim=-1,keepdim=True,correction=0) for x in xs]
    mu=(ma+mb)*.5
    var=.5*(va+vb)+.25*(ma-mb).square()
    def norm(x,e,m,v):
        z=(x-(mu if which!='variance' else m))*torch.rsqrt((var if which!='mean' else v)+g.eps)
        return (z.reshape_as(e)*g.weight[None,:,None,None]+g.bias[None,:,None,None]).to(e.dtype)
    return norm(xs[0],a,ma,va),norm(xs[1],b,mb,vb)

def joint(m,a,b,stages=ALL,which='both'):
    def block(layer,k,x,y):
        if k not in stages:return layer(x),layer(y)
        for i in (0,3):
            x,y=shared(layer[i+1],layer[i](x),layer[i](y),which)
            x,y=F.relu(x),F.relu(y)
        return x,y
    s=[]
    for i,l in enumerate(m.encoders):
        a,b=block(l,f'E{i}' if i<4 else 'B',a,b)
        if i<4:
            s.append((a,b));a,b=F.max_pool2d(a,2),F.max_pool2d(b,2)
    for i in range(4):
        u=m.ups[i]
        a,b=block(m.decoders[i],f'D{3-i}',torch.cat((u(a),s[3-i][0]),1),torch.cat((u(b),s[3-i][1]),1))
    return m.head(a),m.head(b)

def make(x,loc,negative,side):
    p=np.array([[a['bx'],a['by']] if negative else [a['cx'],a['cy']] for a in loc])
    idx=np.round(p).astype(int)
    xx=F.pad(x,(side//2,)*4)
    crop=torch.stack([xx[:,y:y+side,x0:x0+side] for x0,y in idx])
    c=torch.as_tensor(side//2+p-idx,dtype=torch.float32,device='cuda')
    v=torch.as_tensor([[a['tx'],a['ty']] for a in loc],dtype=torch.float32,device='cuda')
    return crop,c,v

def hybrid(x,z,c,r):
    n=x.shape[-1]
    ax=torch.arange(n,dtype=torch.float32,device=x.device)
    grid=torch.stack(torch.meshgrid(ax,ax,indexing='xy'),2)
    d=(grid[None]-c[:,None,None]).abs().amax(-1)
    w=((d-r)/max(6,min(16,r*.5))).clamp(0,1)[:,None]
    alpha=w*w*(3-2*w)
    return x*(1-alpha)+z*alpha,z*(1-alpha)+x*alpha

def read_pair(y,z,c1,c2=None):
    return torch.stack((read_center(y,c1),read_center(z,c1 if c2 is None else c2)),1)

@torch.inference_mode()
def collect_context(m,t,c,v,smoke=False):
    z=deform(t,c,v,1.5,1.5,full=True)
    eq=up(t,1.5)
    eqc=(c+.5)*1.5-.5
    inputs={'native':t,'zoom':z,'equal':eq}
    rec={}
    with torch.autocast('cuda',dtype=torch.float16):
        yt=m(t);yz=m(z)
        rec['plain']=read_pair(yt,yz,c)
        rec['equal']=read_pair(yt,m(eq),c,eqc)
        # Change only the outer or inner part. Same area, different original grids.
        for r in [6,16,36,64,112]:
            outside,inside=hybrid(t,z,c,r)
            rec['mix'+str(r)]=read_pair(m(outside),m(inside),c)
            if r in [16,112]:
                rec['local_shared'+str(r)]=read_pair(*joint(m,t,outside),c)
                rec['zoom_shared'+str(r)]=read_pair(*joint(m,z,inside),c)
        for key,stages in [('all',ALL),('enc',{'E0','E1','E2','E3','B'}),('dec',{'D0','D1','D2','D3'}),('first',{'E0'})]:
            rec[key]=read_pair(*joint(m,t,z,stages),c)
        rec['eq_all']=read_pair(*joint(m,t,eq),c,eqc)
        rec['trial_same']=read_pair(*joint(m,t,t),c)
        if smoke:
            rec['plain_route']=read_pair(*joint(m,t,z,set()),c)
        a=torch.cat(list(rec.values()),1).cpu().numpy()
    keys=[k+'_'+n for k in rec for n in ['a','b']]
    q=dict(zip(keys,a.T))
    assert np.all(np.isfinite(a))
    for k in ('local_shared112','zoom_shared112','trial_same'):
        assert np.max(abs(q[k+'_a']-q[k+'_b']))<.001,(k,q[k+'_a'],q[k+'_b'])
    assert np.max(abs(q['trial_same_a']-q['plain_a']))<.07
    if smoke:assert (rec['plain_route']==rec['plain']).all()
    return [dict(zip(keys,b)) for b in a]
@torch.inference_mode()
def collect_paths(m,t,c,v,smoke=False):
    # Global zoom uses the same output grid and centre. No inter-layer resampling.
    with torch.autocast('cuda',dtype=torch.float16):
        a=collect(m,t);b=collect(m,deform(t,c,v,1.5,1.5,full=True))
        vals=pathways(m,a,b,c).cpu().numpy()
    phi=vals@shap_matrix()
    assert np.max(abs(phi.sum(1)-(vals[:,31]-vals[:,0])))<1e-5
    return [dict(**dict(zip(('E0','E1','E2','E3','B'),hh)),**{f'z{i}':v for i,v in enumerate(u)}) for u,hh in zip(vals,phi)]
def run(tag,which,smoke=False):
    check_rf();m=model(tag)
    start=time.monotonic()
    jobs=list(sites('near').items())
    if smoke:jobs=jobs[:3]
    rows=[]
    for j,(uid,loc) in enumerate(jobs,1):
        pts=loc[:4] if which=='ctx' else loc
        x=norm(rgb(uid))
        for idx in range(0,len(pts),4):
            ls=pts[idx:idx+4]
            for neg in [False,True]:
                t,c,v=make(x,ls,neg,S if which=='ctx' else 192)
                f=collect_context if which=='ctx' else collect_paths
                ans=f(m,t,c,v,smoke)
                for p,res in zip(ls,ans):
                    rows.append(dict(tag=tag,uid=uid,domain=p['domain'],site=p['site'],site_type='b' if neg else 't',**res))
        if j in (1,len(jobs)) or j%20==0:status(start,j,len(jobs),which,tag)
    if not smoke:table(DATA/f'{which}_{tag}.csv',rows)
    else:print(len(rows),list(rows[0])[:12],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--modes',nargs='+',default=['ctx','globalpaths'],choices=['ctx','globalpaths'])
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    for mode in args.modes:
        for tag in args.tags:run(tag,mode,args.smoke)
