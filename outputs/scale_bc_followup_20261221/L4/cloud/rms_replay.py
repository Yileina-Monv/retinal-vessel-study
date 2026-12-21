"""Numerical follow-up: defer rounding at each convolutional cut to after GroupNorm.
Replay the three headline control interventions exactly and retain the first scores.
No change to images, normalization, masks, sampled positions or model weights.
"""
from support import *
from operands import LAYERS,measure,onward,rms,sites,edits,evaluate,SIDE,CORE,HALO,prob
CONTROL=['E1_r2','E2_pool','E3_r2']
KEYS=CONTROL+[k for k in LAYERS if k.endswith(('_c1','_c2'))]
def replay(delta,errors):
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
                for key in KEYS:yield name+'_'+key,p
            return
        org,empty,levels,frac=measure(m,t,t-d,False)
        factors=frac[:,:,0].cpu().numpy()
        metrics=[]
        for idx,name in enumerate(['n','z']):
            a,e=org[idx],empty[idx]
            keep=prob(a[2])
            for key in KEYS:
                j=LAYERS.index(key)
                x=a[0][j];y0=e[0][j]
                if key in CONTROL:assert x.dtype==torch.float32
                if factors[idx,j]==1.:
                    metrics.append(torch.stack([levels[idx,j,0]]*2))
                    yield name+'_'+key,keep
                else:
                    z=torch.lerp(y0.float(),x.float(),frac[idx,j,:,None,None,None])
                    assert z.dtype==torch.float32
                    prior=z.to(x.dtype).float()
                    metrics.append(torch.stack([rms(tensor-y0.float())[0] for tensor in (prior,z)]))
                    yield name+'_'+key,prob(onward(m,a,j,z)[0])
        values=torch.stack(metrics).reshape(2,len(KEYS),2)
        goal=levels.min(0).values[[LAYERS.index(k) for k in KEYS],0]
        err=(values[0]-values[1]).abs()/goal.clamp_min(1e-7)[:,None]
        errors.append(err.cpu().numpy())
    return generate
@torch.inference_mode()
def run(tag):
    start=time.monotonic();net=model(tag);allrows=[];events=[]
    meta={r['uid']:r for r in ROSTER}
    for i,(uid,ps) in enumerate(sites('near').items(),1):
        p=CACHE/'rms_replay'/tag/(uid+'.json')
        a=fresh_log(p)
        if a is None:
            r=meta[uid];ref=Ref(r)
            ix={tuple(u):j for j,u in enumerate(ref.pos)}
            chosen=np.array([ix[(q['y'],q['x'])] for q in ps])
            delta=next(edits(norm(rgb(uid)),ps,r['scale_px']))
            errors=[]
            out,w=evaluate(net,tag,r,'rms_replay',False,(SIDE,replay(delta,errors),True))
            assert errors and len(out)==len(KEYS)*2
            for rec,(_,peak) in zip(out,w['targets']):
                scale,key=rec['arm'].split('_',1)
                rec.update(scale=scale,operation=key,site_D1=rate(peak[chosen]>rec['cut']))
            a={'rows':out,'err':np.array(errors).tolist()}
            cache_rows(p,a)
        allrows+=a['rows']
        events.append(np.array(a['err']))
        if i==1 or i%10==0 or i==115:status(start,i,115,'precision',tag)
    t=pd.DataFrame(allrows)
    assert len(t)==115*2*len(KEYS)
    testscores(t)
    write(t,RAW/('round_check_'+tag+'.csv'))
    err=np.concatenate(events,axis=0)
    assert np.isfinite(err).all()
    detail=[]
    for j,k in enumerate(KEYS):
        for i,v in enumerate(['nominal','promoted']):
            y=err[:,j,i]
            detail.append(dict(tag=tag,stage=k,version=v,windows=len(y),median=np.median(y),p95=np.quantile(y,.95),
                          maximum=y.max(),above_1pct=int((y>.01).sum()),above_5pct=int((y>.05).sum())))
    return detail
def summarize(details):
    report=[];total=0;verified=0;changed=0
    for tag in TAGS:
        a=csvread(RAW/('round_check_'+tag+'.csv'))
        b=csvread(RAW/('ops_ring_'+tag+'.csv'))
        f=a.merge(b,on=['tag','domain','uid','arm','operation','scale'],suffixes=('_new','_orig'),validate='1:1')
        assert len(f)==len(a)
        stable=f[f.operation.isin(CONTROL)]
        assert len(stable)==115*6
        for k in ['D1','site_D1','cut','used_fp','D0']:np.testing.assert_allclose(stable[k+'_new'],stable[k+'_orig'],atol=1e-10,rtol=0)
        verified+=len(stable);total+=len(f)
        changed+=int((abs(f.site_D1_new-f.site_D1_orig)>1e-10).sum())
        for ds,g in f.groupby('domain'):
            for response in ['site_D1','D1']:
                w=g.pivot(index='uid',columns=['scale','operation'],values=response+'_orig')
                z=g.pivot(index='uid',columns=['scale','operation'],values=response+'_new')
                # Loss = reference gain minus intervened gain.
                v=(w.z-w.n)-(z.z-z.n)
                for key in KEYS:row(report,tag,ds,response+'_loss_change',key,v[key])
    dd=pd.DataFrame(details)
    write(dd,SUM/'rms_replay_windows.csv')
    result=pd.DataFrame(report)
    write(result,SUM/'rms_replay.csv')
    print(dd.query("stage in ['E1_r2','E2_pool','E3_r2','E4_c2'] and (version=='promoted' or stage=='E4_c2')").to_string(index=False))
    print(result.iloc[result['mean'].abs().argsort()[-5:]][['tag','domain','series','metric','mean','lo','hi']].to_string(index=False))
    save_audit('rms_replay',rows=total,controls_identical=verified,changed_site_rows=changed,
               max_control_error=dd[dd.stage.isin(CONTROL)].maximum.max(),largest_average_shift_pp=result['mean'].abs().max(),
               post_hoc=True)
if __name__=='__main__':
    import fcntl
    lock=(META/'rms_replay.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    summarize([rec for tag in TAGS for rec in run(tag)])
