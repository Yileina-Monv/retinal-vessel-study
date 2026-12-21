"""Discovery in one source, pre-specified validation in the other. No ring D1 in selection."""
from h2lib import *
from context import make
from real import read_center
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
import argparse
N=32
C=256
PANEL=META/'panels'
def screening_batch(m,t,center,bg,verify=False):
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        states=paths(m,t,verify)
    scores={};rms={};gaps={}
    for b in [0,1]:
        delta=e3(states,'D',b).float()-e3(states,'S',b).float()
        rms[b]=delta.square().mean((2,3))
        for k in ['S','D']:
            z=e3(states,k,b).detach().requires_grad_(True)
            with torch.autocast('cuda',dtype=torch.float16):
                y=change(m,states[k,b],k,b,z)
                spatial=F.avg_pool2d(y.float(),3)
                gap=read_center(spatial,center)-read_center(spatial,bg)
            # Scale to avoid losing half-precision gradients, then undo the scale.
            grad=torch.autograd.grad(gap.sum()*128.,z)[0].float()/128.
            scores[k,b]=(grad*delta).sum((2,3))
            gaps[k,b]=gap.detach()
    # A positive sum predicts recovery in S and suppression in D.
    s=scores['S',1]-scores['S',0];d=scores['D',1]-scores['D',0]
    out=torch.stack([.5*(s+d),s,d,rms[0],rms[1]],1).double().cpu().numpy()
    inner=torch.stack([gaps['S',1]-gaps['S',0],gaps['D',1]-gaps['D',0]],1).double().cpu().numpy()
    assert np.isfinite(out).all() and np.isfinite(inner).all()
    return out,inner
def discover(tag,smoke=False):
    start=time.monotonic();m=model(tag).requires_grad_(False)
    rows=[];byimg=[]
    jobs=list(ORIENT.items())
    if smoke:jobs=[next(v for v in jobs if v[1][0]['domain']==dom) for dom in DOMAINS]
    for i,(uid,ls) in enumerate(jobs,1):
        ds=ls[0]['domain'];ls=ls[:4]
        dest=ARCH/'screen19'/tag/(uid+'.json')
        saved=fresh_log(dest) if not smoke else None
        if saved is None:
            x=norm(rgb(uid))
            t,c,_=make(x,ls,False,160)
            bg=c+t.new_tensor([[a['bx']-a['cx'],a['by']-a['cy']] for a in ls])
            assert float((bg-80).abs().max())<75.
            parts=[screening_batch(m,t[j:j+2],c[j:j+2],bg[j:j+2],i==1 and j==0) for j in range(0,len(ls),2)]
            g,h=[np.concatenate(u,axis=0) for u in zip(*parts)]
            saved=dict(mean=g.mean(0).tolist(),gap=h.mean(0).tolist(),uid=uid,ds=ds)
            if not smoke:cache_rows(dest,saved)
        assert saved['uid']==uid and saved['ds']==ds
        q=np.asarray(saved['mean'])
        assert q.shape==(5,C)
        keys=dict(tag=tag,uid=uid,domain=ds,locations=len(ls))
        byimg.append(dict(**keys,sparse=saved['gap'][0],dense=saved['gap'][1]))
        rows.append(pd.DataFrame(dict(**keys,channel=np.arange(C),score=q[0],s=q[1],d=q[2],energy0=q[3],energy1=q[4])))
        if i in (1,len(jobs)) or i%15==0:status(start,i,len(jobs),'screen19',tag)
    df=pd.concat(rows,ignore_index=True)
    if not smoke:
        write(df,RAW/f'scores19_{tag}.csv')
        write(pd.DataFrame(byimg),RAW/f'gaps19_{tag}.csv')
    return df
def select(discovery):
    # Input contains one source only. Stable index ordering resolves equal scores.
    assert discovery.domain.nunique()==1
    v=discovery.groupby('channel')[['score','s','d','energy0','energy1']].mean().sort_index()
    assert np.array_equal(v.index,np.arange(C))
    rank=(-v.score.values).argsort(kind='stable')
    target,free=rank[:N],rank[N:]
    rms=np.sqrt(v[['energy0','energy1']].to_numpy())
    log=np.log(np.maximum(rms,1e-8))
    cost=np.sum((log[target,None]-log[free][None])**2,2)
    x,y=linear_sum_assignment(cost)
    assert np.array_equal(x,np.arange(N))
    ctrl=free[y]
    assert len(set(np.r_[target,ctrl]))==2*N
    return target,ctrl,v
def finish(tag,df,smoke=False):
    exported=[];panel={};quality=[]
    for test in DOMAINS:
        train=crossfit(test)
        a=df[df.domain==train];b=df[df.domain==test]
        assert not set(a.uid)&set(b.uid)
        chosen,ctrl,v=select(a)
        panel[test]=dict(discovery=train,target=chosen.tolist(),control=ctrl.tolist())
        held=b.groupby('channel').score.mean()
        v['set']='unselected';v.loc[chosen,'set']='target';v.loc[ctrl,'set']='control'
        v['pair']=-1
        for group in [chosen,ctrl]:v.loc[group,'pair']=np.arange(N)
        v['tag']=tag;v['discovery']=train;v['evaluation']=test
        v['held_score']=held
        v['discovery_images']=a.uid.nunique()
        v['evaluation_images']=b.uid.nunique()
        exported.append(v.reset_index())
        quality.append(dict(tag=tag,discovery=train,evaluation=test,n_train=a.uid.nunique(),n_test=b.uid.nunique(),
                        n_train_sites=int(a[a.channel==0].locations.sum()),n_test_sites=int(b[b.channel==0].locations.sum()),
                        spearman=float(spearmanr(v.score,held).statistic),
                        predicted_target=float(v.score[chosen].sum()),predicted_control=float(v.score[ctrl].sum()),
                        held_target=float(held[chosen].sum()),held_control=float(held[ctrl].sum())))
    overlap=len(set(panel[DOMAINS[0]]['target'])&set(panel[DOMAINS[1]]['target']))
    if not smoke:
        PANEL.mkdir(exist_ok=True)
        path=PANEL/f'{tag}.json'
        if path.exists():assert json.loads(path.read_text())==panel
        cache_rows(path,panel)
        write(pd.concat(exported),SUM/f'channels_{tag}.csv')
        save_audit('panel_'+tag,overlap=overlap,quality=quality,panel_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   fixed_at_utc=stamp(),candidate_count=N,sources_disjoint=True)
    print(stamp(),'candidate lists fixed',tag,'distinct sources overlap',overlap,flush=True)
if __name__=='__main__':
    smoke='--smoke' in sys.argv
    for tag in TAGS:
        finish(tag,discover(tag,smoke),smoke)
    print(stamp(),'END SCREEN19',flush=True)