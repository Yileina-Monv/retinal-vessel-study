"""Green sensitivity at native coordinates. No model updates or autocast."""
from support import *
from real import sites,patches,read_center
from contrast import residual
def intervention(c,v,px,raw):
    t=torch.arange(192,device=c.device,dtype=torch.float32)
    xy=torch.stack(torch.meshgrid(t,t,indexing='xy'),-1)
    dif=xy[None]-c[:,None,None,:]
    r=dif.square().sum(-1).sqrt()
    u=(dif*v[:,None,None,:]).sum(-1)/px
    z=(dif*torch.stack([-v[:,1],v[:,0]],1)[:,None,None,:]).sum(-1)/px
    def template(offset):
        return torch.exp(-.5*(((z-offset)/.65)**2+(u/2.8)**2))*(u.abs()<9)*(abs(z-offset)<2.6)
    center=template(0)
    flank=.5*(template(-3)+template(3))
    # Only touch pixels with room for both signs, in both original and erased green.
    # Preserve total nominal dose between the centre and combined flanks.
    valid=(raw.min(0).values>=.012)&(raw.max(0).values<=.988)
    base=center*valid
    side=flank*valid
    a=base.sum((1,2));b=side.sum((1,2))
    assert (a>0).all() and (b>0).all()
    mass=torch.minimum(a,b)
    base=base*(mass/a)[:,None,None]
    side=side*(mass/b)[:,None,None]
    torch.testing.assert_close(base.sum((1,2)),side.sum((1,2)),atol=5e-5,rtol=1e-5)
    return r,base,side,mass
def run_one(net,t,c,v,px):
    std=t.new_tensor(NORM['std'])[None,:,None,None]
    mean=t.new_tensor(NORM['mean'])[None,:,None,None]
    green=t.new_tensor([0.,1.,0.])[None,:,None,None]
    e=t-residual(t,c,v,px)*green
    raw0=t*std+mean;raw1=e*std+mean
    r,ctr,flk,mass=intervention(c,v,px,torch.stack([raw0[:,1],raw1[:,1]]))
    outputs=[]
    for arm,raw in [('intact',raw0),('erased',raw1)]:
        for s in [1.,1.5,2.25]:
            def f(a,rep=1):
                im=up((a-mean)/std,s)
                return read_center(net(im),(c.repeat(rep,1)+.5)*s-.5)
            a=raw.detach().requires_grad_(True)
            response=f(a)
            grad=torch.autograd.grad(response.sum(),a)[0].detach()
            assert torch.isfinite(grad).all()
            g=grad[:,1];energy=g.square()
            E=energy.sum((1,2))
            assert (E>0).all()
            def weighted(q):return (q*energy).sum((1,2))/E
            row0={'raw_z':response.detach(),'raw_mass':mass,
                  'energy_green':E,'green_share':E/grad.square().sum((1,2,3)),
                  'rms_radius_px':weighted(r.square()).sqrt(),'mean_radius_px':weighted(r),
                  'near_3px':weighted(r<=3),'near_6px':weighted(r<=6),
                  'near_2ref':weighted(r<=2*px),'near_4ref':weighted(r<=4*px)}
            with torch.no_grad():
                for key,q in [('center',ctr),('flank',flk)]:
                    row0['gradient_'+key]=-(g*q).sum((1,2))
                    direction=-green*q[:,None,:,:]
                    for label,eps in [('small',.001),('large',.004)]:
                        plus=raw+eps*direction;minus=raw-eps*direction
                        assert min(plus.min().item(),minus.min().item())>=-1e-5
                        assert max(plus.max().item(),minus.max().item())<=1.00001
                        yplus,yminus=f(torch.cat([plus,minus]),2).chunk(2)
                        row0['fd_'+label+'_'+key]=(yplus-yminus)/(2*eps)
            for method in ['gradient','fd_small','fd_large']:
                row0[method+'_gap']=row0[method+'_center']-row0[method+'_flank']
            val=torch.stack(list(row0.values()),1).cpu().numpy()
            assert np.isfinite(val).all()
            outputs.append([dict(state=arm,scale=s,**dict(zip(row0,map(float,r)))) for r in val])
    return outputs
def run(tag):
    net=model(tag).requires_grad_(False)
    jobs=sites('near')
    sizes={r['uid']:r['scale_px'] for r in ROSTER}
    rows=[];start=time.monotonic()
    for j,(uid,ps) in enumerate(jobs.items(),1):
        p=CACHE/'gradient'/tag/(uid+'.json')
        part=fresh_log(p)
        if part is None:
            x=norm(rgb(uid));part=[]
            for i in range(0,len(ps),4):
                chunk=ps[i:i+4]
                t,c,v=patches(x,chunk)
                for block in run_one(net,t,c,v,sizes[uid]):
                    for r,a in zip(block,chunk):
                        part.append(dict(uid=uid,domain=a['domain'],tag=tag,site=a['site'],**r))
            cache_rows(p,part)
        assert len(part)==len(ps)*6
        rows+=part
        if j in (1,3,115) or j%20==0:status(start,j,len(jobs),'gradient',tag)
    assert all(p.grad is None for p in net.parameters())
    write(pd.DataFrame(rows),RAW/f'derivative_{tag}.csv')
def summary():
    allrows=[];quality=[]
    for tag in TAGS:
        a=csvread(RAW/f'derivative_{tag}.csv')
        assert len(a)==806*6 and not a.duplicated(['uid','site','state','scale']).any()
        assert np.isfinite(a.select_dtypes('number').values).all()
        for (ds,arm),g in a.groupby(['domain','state']):
            for s,q in g.groupby('scale'):
                for method in ['fd_small','fd_large']:
                    for key in ['center','flank','gap']:
                        x=q['gradient_'+key];y=q[method+'_'+key]
                        quality.append(dict(tag=tag,domain=ds,state=arm,scale=s,key=key,method=method,
                                     sites=len(x),mae=abs(x-y).mean(),median_abs=abs(x-y).median(),
                                     relative_mae=abs(x-y).sum()/abs(x).sum(),sign_agree=((x*y)>0).mean(),pearson=x.corr(y)))
            for key in ['rms_radius_px','mean_radius_px','near_3px','near_6px','near_2ref','near_4ref','green_share','energy_green','raw_z']+[f'{m}_{k}' for m in ['gradient','fd_small','fd_large'] for k in ['center','flank','gap']]:
                unit='pp' if key.startswith('near_') or key=='green_share' else 'px' if key.endswith('_px') else 'logit' if key=='raw_z' else 'energy' if key=='energy_green' else 'logit_per_intensity'
                factor=100 if unit=='pp' else 1
                t=g.pivot_table(index='uid',columns='scale',values=key,aggfunc='mean')
                assert t.shape[1]==3 and not t.isna().any().any()
                for lab,v in [('s1',t[1]),('s1.5',t[1.5]),('s2.25',t[2.25]),('z-n',t[1.5]-t[1]),('h-z',t[2.25]-t[1.5])]:
                    row(allrows,tag,ds,arm+'_'+key,lab,v,unit,factor)
    checks=pd.DataFrame(quality)
    write(checks,SUM/'gradient_finite.csv')
    combined('gradient',[pd.DataFrame(allrows)],['intact_near_3px','intact_gradient_gap','erased_gradient_gap'],['z-n','h-z'])
    save_audit('gradient',rows=806*6*2,crops=806,autocast=False,tf32=False,inputs='native RGB 0..1',eps=[.001,.004],weights_frozen=True,
               finite_checks=len(checks),min_cor_small=checks.query("method=='fd_small'").pearson.min())
if __name__=='__main__':
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    for t in TAGS:run(t)
    summary()