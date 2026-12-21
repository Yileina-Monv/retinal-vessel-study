"""Localisation at each encoder operation, with within-scale RMS interventions and replay."""
from support import *
from real import sites,patches,read_center
from contrast import residual
from signal_test import edits
from paired import SIDE,CORE,HALO,evaluate,read as prob
from common import logit
OPS=['c1','gn1','r1','c2','gn2','r2']
ORDER=[(i,k,f'E{i}_{op}') for i in range(5) for k,op in enumerate(OPS+(['pool'] if i<4 else []))]
LAYERS=[w[-1] for w in ORDER]
E3=LAYERS.index('E3_r2')
def decode(m,skip,x):
    for j in range(4):
        x=m.decoders[j](torch.cat((m.ups[j](x),skip[3-j]),1))
    return m.head(x)
def encode(m,x):
    acts=[];skip=[]
    for i,mod in enumerate(m.encoders):
        for op in mod:
            x=op(x);acts.append(x)
        if i<4:
            skip.append(x)
            x=F.max_pool2d(x,2);acts.append(x)
    return acts,skip,decode(m,skip,x)
def onward(m,dest,idx,z):
    i,k,_=ORDER[idx]
    # A cut following pooling leaves the skip at the preceding block unchanged.
    skip=dest[1][:i+int(k==6)]
    trace=None
    if k==6:
        i+=1;k=-1
    for j in range(i,5):
        for op in list(m.encoders[j].children())[(k+1 if j==i else 0):]:
            z=op(z)
        if j==3:trace=z
        if j<4:
            skip.append(z)
            z=F.max_pool2d(z,2)
    assert len(skip)==4
    return decode(m,skip,z),trace
def rms(v):
    return v.float().square().mean((1,2,3)).sqrt()
def measure(m,t,er,verify):
    org=[];empty=[];mags=[]
    for s in [1.,1.5]:
        a=encode(m,up(t,s));b=encode(m,up(er,s))
        org.append(a);empty.append(b)
        mags.append(torch.stack([rms(p.float()-q.float()) for p,q in zip(a[0],b[0])]))
        if verify:
            assert torch.equal(a[2],m(up(t,s)))
            assert torch.equal(b[2],m(up(er,s)))
            expected={j:decode(m,a[1][:j]+b[1][j:],b[0][-1]) for j in range(5)}
            for j,(i,k,name) in enumerate(ORDER):
                assert torch.equal(onward(m,a,j,a[0][j])[0],a[2]),name
                assert torch.equal(onward(m,a,j,b[0][j])[0],expected[i+int(k==6)]),name
    levels=torch.stack(mags)
    target=levels.min(0).values
    assert torch.isfinite(levels).all()
    frac=torch.where(levels>0,target/levels.clamp_min(1e-20),torch.ones_like(levels)).clamp(0,1)
    return org,empty,levels,frac
def adjusted(m,a,b,j,fraction):
    x=a[0][j];y=b[0][j]
    z=torch.lerp(y.float(),x.float(),fraction[:,None,None,None]).to(x.dtype)
    v,tr=onward(m,a,j,z)
    return v,tr,z
def local(m,t,er,c,b,verify):
    org,empty,levels,frac=measure(m,t,er,verify)
    result=[]
    for idx,s in enumerate([1.,1.5]):
        def score(v):return read_center(v,(c+.5)*s-.5)-read_center(v,(b+.5)*s-.5)
        a=org[idx];e=empty[idx]
        raw=score(a[2]);zero=score(e[2])
        res={'gap':raw,'erased':zero,'rgb':rms(up(t,s)-up(er,s))}
        for j,key in enumerate(LAYERS):
            v,tr,z=adjusted(m,a,e,j,frac[idx,j])
            res['base_'+key]=levels[idx,j]
            res['factor_'+key]=frac[idx,j]
            res['observed_'+key]=rms(z.float()-e[0][j].float())
            res['gap_'+key]=score(v)
            if j<=E3:
                assert tr is not None
                res['trace_'+key]=rms(tr.float()-e[0][E3].float())
        for j in range(5):
            v=decode(m,a[1][:j]+e[1][j:],e[0][-1])
            res[f'zero_{j}']=score(v)
        vals=torch.stack(list(res.values()),1).cpu().numpy()
        assert np.isfinite(vals).all()
        result.append([dict(scale=s,**dict(zip(res,map(float,z)))) for z in vals])
    return result
def ring_callable(delta):
    def generate(m,t,verify,groups):
        assert len(groups)==1
        iy,ix=groups[0]
        y=iy*CORE-HALO;u=ix*CORE-HALO
        h,w=delta.shape[-2:]
        y0,y1=max(y,0),min(y+SIDE,h)
        x0,x1=max(u,0),min(u+SIDE,w)
        d=torch.zeros_like(t)
        d[:,1,y0-y:y1-y,x0-u:x1-u]=delta[1,y0:y1,x0:x1]
        if not bool(d.any()):
            for name,s in [('n',1.),('z',1.5)]:
                p=prob(m(up(t,s)))
                for key in ['original','erase',*LAYERS]:yield name+'_'+key,p
            return
        org,empty,levels,frac=measure(m,t,t-d,verify)
        factors=frac[:,:,0].cpu().numpy()
        for idx,name in enumerate(['n','z']):
            a,e=org[idx],empty[idx]
            keep=prob(a[2])
            yield name+'_original',keep
            yield name+'_erase',prob(e[2])
            for j,key in enumerate(LAYERS):
                if factors[idx,j]==1:yield name+'_'+key,keep
                else:yield name+'_'+key,prob(adjusted(m,a,e,j,frac[idx,j])[0])
    return generate
def lattice_ring(m,tag,row,x,ps,i):
    ref=Ref(row)
    ix={tuple(u):j for j,u in enumerate(ref.pos)}
    chosen=np.array([ix[(p['y'],p['x'])] for p in ps])
    other=np.setdiff1d(np.arange(len(ref.pos)),chosen)
    delta=next(edits(x,ps,row['scale_px']))
    output,extra=evaluate(m,tag,row,'operations',i<=2,(SIDE,ring_callable(delta),True))
    assert len(output)==2*(2+len(LAYERS))
    original={a['arm'][0]:a['cut'] for a in output if a['arm'].endswith('_original')}
    for d,(center,peak) in zip(output,extra['targets']):
        s,key=d['arm'].split('_',1)
        cut=d['cut']
        d.update(scale=s,operation=key,sites=len(ps),site_D0=rate(center[chosen]>cut),
                 site_D1=rate(peak[chosen]>cut),rest_D1=rate(peak[other]>cut),
                 site_fixedcut=rate(peak[chosen]>original[s]),site_margin=rate(logit(peak[chosen])-logit(cut)))
    return output
@torch.inference_mode()
def run(tag,mode,smoke=False):
    m=model(tag)
    meta={r['uid']:r for r in ROSTER};jobs=list(sites('near').items())
    if smoke:jobs=jobs[:2]
    data=[];start=time.monotonic()
    for i,(uid,ps) in enumerate(jobs,1):
        dest=CACHE/('ops_'+mode)/tag/(uid+'.json')
        part=fresh_log(dest) if not smoke else None
        if part is None:
            x=norm(rgb(uid));row=meta[uid];part=[]
            if mode=='local':
                for j in range(0,len(ps),4):
                    group=ps[j:j+4];t,c,v=patches(x,group)
                    b=c+t.new_tensor([[p['bx']-p['cx'],p['by']-p['cy']] for p in group])
                    er=t-residual(t,c,v,row['scale_px'])*t.new_tensor([0.,1.,0.])[None,:,None,None]
                    with torch.autocast('cuda',dtype=torch.float16):
                        out=local(m,t,er,c,b,i==1 and not j)
                    for mat in out:
                        for p,r in zip(group,mat):
                            part.append(dict(uid=uid,domain=p['domain'],tag=tag,site=p['site'],**r))
            else:part=lattice_ring(m,tag,row,x,ps,i)
            if not smoke:cache_rows(dest,part)
        data+=part
        if i in (1,3,115) or i%10==0:status(start,i,len(jobs),'ops',mode,tag)
    if not smoke:write(pd.DataFrame(data),RAW/f'ops_{mode}_{tag}.csv')
if __name__=='__main__':
    import argparse
    q=argparse.ArgumentParser()
    q.add_argument('--smoke',action='store_true')
    q.add_argument('--modes',nargs='+',default=['local','ring'])
    args=q.parse_args()
    for mode in args.modes:
        for t in TAGS:run(t,mode,args.smoke)
