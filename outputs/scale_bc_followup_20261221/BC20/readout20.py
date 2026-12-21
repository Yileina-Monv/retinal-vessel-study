"""Exploratory output control. Same model logits and labelled points, alternate reconstruction only."""
from bench import *
from paired import layout,batches,CORE
from photo20 import pack20
from fractions import Fraction
RECS=['orig','direct','exact','centre','max']
def integral(prob,s):
    # All cell borders lie on the grid further split by the scale denominator.
    rat=Fraction(s)
    v=prob.repeat_interleave(rat.denominator,-1).repeat_interleave(rat.denominator,-2)
    return F.avg_pool2d(v,rat.numerator,rat.numerator)
def act(m,t,k,q,verify):
    s=STEPS[k]
    y=m(up(t,s))
    native=y.float().sigmoid()
    def sample(v):
        return F.grid_sample(v.float(),q[None,None],mode='bilinear',align_corners=False)[0,0,0]
    a=back(y,SIDE)[:,None]
    b=integral(native,s)
    c=F.interpolate(native,size=(SIDE,SIDE),mode='bilinear',align_corners=False)
    d=F.adaptive_max_pool2d(native,(SIDE,SIDE))
    if verify:
        assert a.shape==b.shape==c.shape==d.shape==(1,1,SIDE,SIDE)
        torch.testing.assert_close(b.mean(),native.mean(),atol=5.e-7,rtol=1.e-5)
        assert (a-d).max()<1.e-6 and (b-d).max()<1.e-6
        # Independent area-overlap quadrature, including the corners and interior.
        with torch.autocast('cuda',enabled=False):
            n=native.shape[-1]
            axis=torch.arange(n,dtype=torch.float64,device=t.device)
            ii=torch.tensor([0,1,2,23,77,107,127,192,254,383],dtype=torch.long,device=t.device)
            start=s*ii.double()[:,None]
            w=(torch.minimum(start+s,axis+1)-torch.maximum(start,axis)).clamp_min(0)/s
            actual=b[0,0].index_select(0,ii).index_select(1,ii)
            torch.testing.assert_close(w@native[0,0].double()@w.T,actual.double(),atol=1.e-6,rtol=1.e-6)
    return torch.stack([sample(v) for v in [a,native,b,c,d]])
@torch.inference_mode()
def evalone(tag,m,row,verify):
    uid=row['uid'];r=Ref(row);x=norm(rgb(uid));n=len(r.pos)
    groups,ids,local,nq,_,_=layout(r,False,(SIDE-CORE)//2)
    arms=[s+'_'+method for s in 'zh' for method in RECS]
    scores=np.full((len(arms),nq),np.nan,np.float32)
    for start,t in batches(x,groups,1,SIDE):
        ix=np.flatnonzero(ids==start)
        q=torch.tensor(2*(np.round(local[ix,::-1]*32)/32+.5)/SIDE-1,device=t.device,dtype=torch.float32)
        with torch.autocast('cuda',dtype=torch.float16):
            scores[:,ix]=torch.cat([act(m,t,k,q,verify and start==0) for k in 'zh']).cpu().numpy()
    assert np.isfinite(scores).all()
    rows=[];ts=[]
    for k,w in zip(arms,scores):
        cross=np.where(r.ok,w[:5*n].reshape(n,5),0)
        b=w[5*n:]
        sc=local_scores(r,cross,b)
        rows.append(dict(tag=tag,uid=uid,domain=row['domain'],tiles=len(groups),arm=k,**sc))
        ts.append([cross[:,0],cross.max(1)])
    ls=ORIENT.get(uid,[])
    add_points(rows,dict(pos=r.pos,targets=ts),ls)
    return dict(rows=rows,audit=dict(uid=uid,tag=tag,domain=row['domain'],tiles=len(groups))),dict(arms=arms,pick=site_index(r.pos,ls),targets=np.asarray(ts))
def run(tag,smoke=False):
    key='readout20'
    out=ARCH/key/tag;out.mkdir(parents=True,exist_ok=True)
    print(stamp(),'START',key,tag,'smoke',smoke)
    m=model(tag)
    start=time.monotonic();obs=[];checked=False
    jobs=ROSTER if not smoke else [next(r for r in ROSTER if r['domain']==d and r['uid'] in ORIENT) for d in ['IDRiD','MAPLES']]
    for i,r in enumerate(jobs,1):
        fn=out/(r['uid']+'.json')
        v=fresh_log(fn) if not smoke else None
        if v is None:
            v,a=evalone(tag,m,r,not checked)
            checked=True
            orig=ARCH/'space20'/tag/(r['uid']+'.json')
            with np.load(orig.with_suffix('.npz'),allow_pickle=False) as z:
                for k in ['z_orig','h_orig']:
                    np.testing.assert_array_equal(a['targets'][a['arms'].index(k)],z['targets'][z['arms'].tolist().index(k),:2])
            if not smoke:
                np.savez_compressed(fn.with_suffix('.npz'),**a)
                cache_rows(fn,v)
        obs+=v['rows']
        if i==1 or i%10==0 or i==len(jobs):print(stamp(),tag,key,i,len(jobs),round(time.monotonic()-start,1))
    d=pd.DataFrame(obs)
    assert len(d)==len(jobs)*10 and not d.duplicated(['arm','uid']).any()
    testscores(d)
    if not smoke:
        write(d,RAW/f'{key}_{tag}.csv')
        pack20(list(out.glob('*.json'))+list(out.glob('*.npz')),META,key+'_'+tag)
    print(stamp(),'COMPLETE',tag,key,'smoke',smoke)
if __name__=='__main__':
    if '--smoke' in sys.argv:run('I27',True)
    for tag in ALL if '--all' in sys.argv else [t for t in sys.argv if t in ALL]:run(tag)
    print(stamp(),'END readout20')
