"""All F/I/M assignments, including the I27 versus M27 factorial and 6 three-source controls."""
from support import *
from recombine import segment
from whole import predict
def word(tag,mask):
    return ''.join(tag if mask&(1<<j) else 'F' for j in range(3))
@torch.inference_mode()
def launch():
    a=csvread(RAW/'recombine.csv')
    assert set(a.name)=={'F0'}|{tag+str(j) for tag in TAGS for j in range(1,8)}
    a['name']=a.name.map(lambda k:'FFF' if k=='F0' else word(k[0],int(k[-1])))
    extra=sorted({''.join(z) for z in itertools.product('FIM',repeat=3)}-set(a.name))
    assert len(extra)==12
    weights={k:model(v).state_dict() for k,v in zip('FIM',['F0','I27','M27'])}
    nets={}
    for code in extra:
        s={k:weights[code[segment(k)]][k] for k in weights['F']}
        m=UNet().eval().cuda()
        m.load_state_dict(s,strict=True)
        assert all(torch.equal(u,s[k]) for k,u in m.state_dict().items())
        nets[code]=m
    start=time.monotonic();rows=[]
    for i,r in enumerate(ROSTER,1):
        uid=r['uid'];dest=CACHE/'crossweights'/(uid+'.json')
        part=fresh_log(dest)
        if part is None:
            part=[];x=norm(rgb(uid));ref=Ref(r)
            for name,m in nets.items():
                for s in [1.,1.5]:
                    z,full=predict(m,x,s)
                    t=all_scores(ref,ref.remap(z))
                    del full,z
                    part.append(dict(uid=uid,domain=r['domain'],name=name,scale=s,**t))
            cache_rows(dest,part)
        assert len(part)==24
        rows+=part
        if i in (1,3,121) or i%10==0:status(start,i,len(ROSTER),'crossweights')
    df=pd.concat([a,pd.DataFrame(rows)],ignore_index=True)
    assert df.name.nunique()==27 and len(df)==121*2*27 and not df.duplicated(['uid','name','scale']).any()
    testscores(df)
    write(df,RAW/'weights27.csv')
def analysis():
    df=csvread(RAW/'weights27.csv')
    assoc=[];raw=[];factor=[]
    for ds,g in df.groupby('domain'):
        for measure in ['D1','D0','auc','dice','fixed_D1','D1_5','D1_30','far_recall']:
            view=g.pivot(index='uid',columns=['scale','name'],values=measure)
            assert np.isfinite(view.values).all()
            for phase,a in [('n',view[1.]),('z',view[1.5]),('gain',view[1.5]-view[1.])]:
                for k in a:row(raw,'mix',ds,measure+'_'+phase,k,a[k])
                for start,end in [('F','I'),('F','M'),('I','M')]:
                    c=[word(end,i).replace('F',start) for i in range(8)]
                    v=a[c];avg=decomp(v,[1,2,4],['early','deep','decoder'])
                    def add(k,u):row(assoc,start+'-'+end,ds,measure+'_'+phase,k,u)
                    add('total',v.iloc[:,7]-v.iloc[:,0])
                    for j,k in enumerate(avg.columns):
                        add(k,avg[k])
                        add(k+'_only',v.iloc[:,1<<j]-v.iloc[:,0])
                        add(k+'_remove',v.iloc[:,7]-v.iloc[:,7-(1<<j)])
                        aa=[w for w in a if w[j]==start]
                        bb=[w[:j]+end+w[j+1:] for w in aa]
                        assert len(aa)==9
                        add(k+'_marginal',a[bb].mean(axis=1)-a[aa].mean(axis=1))
                    if measure=='D1' and phase=='gain':
                        factor.append(avg.assign(tag=start+'-'+end,domain=ds,a=v.iloc[:,0],b=v.iloc[:,7]).reset_index())
    write(pd.DataFrame(raw),SUM/'weights27_scores.csv')
    write(pd.concat(factor),RAW/'weights27_attribution.csv')
    z=pd.DataFrame(assoc)
    ref=csvread(SUM/'recombine.csv')
    ref['tag']=ref.tag.map({'I27':'F-I','M27':'F-M'})
    ref['series']=ref.series.str.replace('_delta','_gain')
    cmp=ref.merge(z,on=['domain','tag','series','metric'],suffixes=('_a','_b'),validate='1:1')
    assert len(cmp)>500
    np.testing.assert_allclose(cmp.mean_a,cmp.mean_b,atol=1e-8)
    combined('weights27',[z],['D1_gain'],['early','deep','decoder','total'])
    save_audit('weights27',models=27,whole_rows=len(df),overlap=len(cmp),matched_F0=True,orders=6)
if __name__=='__main__':
    launch();analysis()