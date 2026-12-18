"""Trace an actual, localized green-channel residual inside EACH scale.

Each replacement is on the original feature grid at that scale. Nothing from
one grid is interpolated onto another. Images in each pair differ only in the
measured local green residual. The final quantity is a difference of differences.
"""
from common import *
from paired import collect,tail
from contrast import residual
from real import patches,sites,pathways,shap_matrix,read_center
import argparse
KEYS=('E0','E1','E2','E3','B')
def delta_norm(m,low,high):
    # E3 alone. Only the norm is carried between the two scales.
    def encoder(v):
        for i in range(4):
            v=m.encoders[i](v)
            if i<3:v=F.max_pool2d(v,2)
        return v.float()
    d=encoder(high)-encoder(low)
    return d.flatten(1).norm(dim=1)

def trace(m,low,high,c,b,levels,focus=False):
    er=collect(m,low);org=collect(m,high)
    r=None if focus else pathways(m,er,org,c,b)
    alt={}
    def read(feat):
        z=tail(m,feat,'B')
        return torch.stack([read_center(z,c),read_center(z,b)],1)
    # From a network with all paths intact, restore the erased E3 in just
    # the four or sixteen cells containing the center and its surroundings.
    a=org['E3'];e=er['E3']
    if focus:
        for key,state in [('z0',er),('z31',org)]:
            alt[key]=torch.stack([read_center(state['logit'],c),read_center(state['logit'],b)],1)
        alt['z23']=read(dict(org,E3=e))
    ax=torch.arange(a.shape[-1],device=a.device,dtype=torch.float32)
    q=torch.stack(torch.meshgrid(ax,ax,indexing='xy'),2)
    d=(q[None]-((c+.5)/8-.5)[:,None,None]).abs().amax(-1)
    for radius in [1,2]:
        inside=d[:,None]<radius
        assert bool((inside.flatten(1).sum(1)==(2*radius)**2).all())
        if focus:
            diff=(a.float()-e.float()).square()
            energy=(diff*inside).flatten(1).sum(1)/diff.flatten(1).sum(1)
            alt['energy'+str(radius)]=energy[:,None].expand(-1,2)
        alt['inside'+str(radius)]=read(dict(org,E3=torch.where(inside,e,a)))
        alt['outside'+str(radius)]=read(dict(org,E3=torch.where(inside,a,e)))
    for name,factor in levels.items():
        assert torch.all((factor>=0)&(factor<=1))
        same=torch.lerp(e.float(),a.float(),factor[:,None,None,None]).to(a.dtype)
        alt[name]=read(dict(org,E3=same))
        if focus:
            observed=(same.float()-e.float()).flatten(1).norm(dim=1)
            alt['norm_'+name]=observed[:,None].expand(-1,2)
    return r,alt

@torch.inference_mode()
def run(tag,smoke=False,focus=False,deadline=None):
    stem='trace_e3' if focus else 'trace_green'
    m=model(tag);start=time.monotonic()
    px={r['uid']:r['scale_px'] for r in cohort()}
    jobs=list(sites('near').items())
    if smoke:jobs=jobs[:3]
    rows=[]
    folder=CACHE/stem/tag
    folder.mkdir(exist_ok=True,parents=True)
    for j,(uid,points) in enumerate(jobs,1):
        if deadline is not None and time.monotonic()>deadline:
            print('Time limit, only complete records cached.',flush=True)
            return False
        file=folder/(uid+'.json')
        if file.exists() and not smoke:
            rows+=json.loads(file.read_text());continue
        x=norm(rgb(uid));block=[]
        size=6 if focus else 2
        for i in range(0,len(points),size):
            ls=points[i:i+size]
            t,c,v=patches(x,ls)
            b=c+t.new_tensor([[p['bx']-p['cx'],p['by']-p['cy']] for p in ls])
            erase=t-residual(t,c,v,px[uid])*t.new_tensor([0,1,0])[None,:,None,None]
            with torch.autocast('cuda',dtype=torch.float16):
                levels=torch.stack([delta_norm(m,up(erase,s),up(t,s)) for s in (1.,1.5)])
                rms=levels/levels.new_tensor([1.,1.5])[:,None]
                fractions={k:v.amin(0,keepdim=True)/v.clamp_min(1e-12)
                           for k,v in [('same_l2',levels),('same_rms',rms)]}
                fractions['half_e3']=torch.full_like(levels,.5)
                norms=levels.cpu().numpy()
            for jscale,(s,k) in enumerate([(1.,'n'),(1.5,'z')]):
                with torch.autocast('cuda',dtype=torch.float16):
                    u,h=trace(m,up(erase,s),up(t,s),(c+.5)*s-.5,(b+.5)*s-.5,
                              {key:f[jscale] for key,f in fractions.items()},focus)
                mat=None if focus else u.cpu().numpy()
                extra={key:a.cpu().numpy() for key,a in h.items()}
                for idx,p in enumerate(ls):
                    for side,site in enumerate(('t','b')):
                        rec=dict(uid=uid,tag=tag,domain=p['domain'],site=p['site'],scale=k,site_type=site)
                        rec['e3norm']=float(norms[jscale,idx])
                        if not focus:
                            vals=mat[idx,:,side].astype(float)
                            phi=vals@shap_matrix()
                            assert abs(phi.sum()-vals[31]+vals[0])<1e-6 and np.isfinite(phi).all()
                            rec.update(dict(zip(KEYS,phi.tolist())))
                            rec.update({f'z{n}':v for n,v in enumerate(vals.tolist())})
                        rec.update({key:float(a[idx,side]) for key,a in extra.items()})
                        block.append(rec)
        rows+=block
        if not smoke:
            tmp=file.with_suffix('.pending');tmp.write_text(json.dumps(block));tmp.replace(file)
        if j in (1,len(jobs)) or j%20==0:status(start,j,len(jobs),'trace green',tag)
    if not smoke:table(DATA/f'{stem}_{tag}.csv',rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tags',nargs='+',default=['I27','M27'])
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--e3',action='store_true')
    ap.add_argument('--minutes',type=float)
    a=ap.parse_args()
    deadline=time.monotonic()+a.minutes*60 if a.minutes else None
    for t in a.tags:
        if run(t,a.smoke,a.e3,deadline) is False:break
