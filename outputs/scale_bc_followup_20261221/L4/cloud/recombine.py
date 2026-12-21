"""Factorial recombination of pretrained and finetuned weights on identical full photographs."""
from support import *
from whole import predict
def segment(k):
    if k.startswith('encoders.'):
        return 0 if int(k.split('.')[1])<2 else 1
    assert k.split('.')[0] in ['decoders','ups','head']
    return 2
def load():
    f=model('F0');low=f.state_dict()
    counts=[sum(t.numel() for k,t in low.items() if segment(k)==i) for i in range(3)]
    assert sum(counts)==7763041 and min(counts)>0
    print('parameters',counts,flush=True)
    nets={'F0':f}
    for tag in TAGS:
        ref=model(tag);hi=ref.state_dict()
        assert set(low)==set(hi)
        for mask in range(8):
            state={k:(hi[k] if mask & (1<<segment(k)) else low[k]) for k in low}
            m=UNet().cuda().eval()
            m.load_state_dict(state,strict=True)
            assert all(torch.equal(state[k],v) for k,v in m.state_dict().items())
            if mask in (0,7):
                anchor=f if not mask else ref
                for k,t in anchor.state_dict().items():assert torch.equal(t,state[k])
                with torch.autocast('cuda',dtype=torch.float16):
                    x=torch.linspace(-1,1,3*128*128,device='cuda').reshape(1,3,128,128)
                    assert torch.equal(m(x),anchor(x))
            if mask:nets[tag+str(mask)]=m
    return nets,counts
@torch.inference_mode()
def evaluate():
    nets,counts=load()
    assert len(nets)==15
    paths=CACHE/'recombine'
    rows=[];begin=time.monotonic()
    for i,r in enumerate(ROSTER,1):
        uid=r['uid'];dest=paths/(uid+'.json')
        part=fresh_log(dest)
        if part is None:
            part=[]
            ref=Ref(r)
            x=norm(rgb(uid))
            for name,m in nets.items():
                for s in [1.,1.5]:
                    y,z=predict(m,x,s)
                    a=ref.remap(y)
                    del y,z
                    t=all_scores(ref,a)
                    part.append(dict(uid=uid,domain=r['domain'],name=name,scale=s,**t))
            cache_rows(dest,part)
        assert len(part)==30 and all(t['uid']==uid for t in part)
        rows.extend(part)
        if i in (1,3,121) or i%10==0:status(begin,i,len(ROSTER),'recombine')
    df=pd.DataFrame(rows)
    testscores(df)
    write(df,RAW/'recombine.csv')
    return counts
def summary(counts):
    df=csvread(RAW/'recombine.csv')
    assert len(df)==121*30 and not df.duplicated(['uid','name','scale']).any()
    assert set(df.uid)==set(r['uid'] for r in ROSTER)
    testscores(df)
    samples=[];per=[];comp=[]
    for tag in TAGS:
        use=['F0']+[tag+str(i) for i in range(1,8)]
        for ds,d in df[df.name.isin(use)].groupby('domain'):
            for measure in ['D1','D0','D1_5','D1_30','auc','dice','fixed_D1','far_recall','far_D1']:
                m=d.pivot(index='uid',columns=['scale','name'],values=measure)
                assert np.isfinite(m.values).all()
                a=m[1.][use];b=m[1.5][use]
                for arm,v in [('n',a),('z',b),('delta',b-a)]:
                    def add(k,t):row(samples,tag,ds,measure+'_'+arm,k,t)
                    v=v.copy();v.columns=list(range(8))
                    avg=decomp(v,[1,2,4],['early','deep','decoder'])
                    for j in range(8):add('mask'+str(j),v[j])
                    add('total',v[7]-v[0])
                    for k,bit in zip(avg,[1,2,4]):
                        add(k,avg[k]);add(k+'_only',v[bit]-v[0]);add(k+'_remove',v[7]-v[7-bit])
                    if arm=='delta' and measure=='D1':
                        sel=d.groupby('uid').n.first()>=5
                        for k in avg:add(k+'_min5',avg[k][sel])
                        per.append(avg.assign(domain=ds,tag=tag,initial=v[0],full=v[7]).reset_index())
                        comp.append((tag,ds,v))
    for ds in ['IDRiD','MAPLES']:
        c={tag:v for tag,d,v in comp if d==ds}
        assert c[TAGS[0]].index.equals(c[TAGS[1]].index)
        np.testing.assert_allclose(c[TAGS[0]][0],c[TAGS[1]][0],atol=1e-12)
    write(pd.concat(per),RAW/'recombine_contribution.csv')
    combined('recombine',[pd.DataFrame(samples)],['D1_delta'],['mask0','mask7','total','early','deep','decoder'])
    save_audit('recombine',parameters=counts,observations=len(df),models=15,images=121,shared_F0=True,orders=6,endpoint_identity=True)
if __name__=='__main__':summary(evaluate())