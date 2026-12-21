"""Photo vs point aggregation, leave-one-photo-out and a direct contrast across the two finite image collections."""
from photo20 import *
ROOT=BASE/'continuation'/'summary'
OUT=ROOT/'domain21'
DOMS=['IDRiD','MAPLES']
def collect(scope):
    endpoint='D1' if scope=='all' else 'site_D1'
    keys=['domain','uid','tag']
    def read_effect(stage):
        a=frame20(ROOT/stage/'effects_by_photo.csv')
        return a.loc[a.endpoint.eq(endpoint)].set_index(keys).sort_index()
    x=read_effect('kernel20')
    g=frame20(ROOT/'kernel20'/'by_point_group.csv')
    g=g.loc[g.scope.eq(scope)].set_index(keys).sort_index()
    assert x.index.equals(g.index) and x.index.is_unique
    df=x[['net','h_early_raw','h_early_vs_sham','h_E3_raw']].copy()
    df['z_early_after']=-x.z_early_raw
    df['z_early_vs_sham_after']=-x.z_early_vs_sham
    df['n']=g.n
    df['restored']=g.change_early_on_l
    df['both_missed']=g.change_early_on_m
    df['new_misses']=-g.change_early_on_hits
    df['target']=g.change_early_score
    df['cut']=g.change_early_cut
    np.testing.assert_allclose(df.h_early_raw,df.restored+df.both_missed+df.new_misses,atol=1.e-12)
    np.testing.assert_allclose(df.h_early_raw,df.target+df.cut,atol=1.e-12)
    if scope=='oriented':
        y=read_effect('content20')
        assert x.index.equals(y.index)
        np.testing.assert_allclose(y.net,x.net,atol=1.e-12)
        for k in ['hgain_real','zgain_real','h_position','h_channels','z_position','z_channels']:df[k]=y[k]
    assert df.notna().all().all() and df.n.gt(0).all()
    df=df.reset_index()
    assert df.groupby(['domain','uid']).n.nunique().eq(1).all()
    return df
def main():
    effects=[];denoms=[];replicated=0
    for scope in ['all','oriented']:
        raw=collect(scope)
        ep='D1' if scope=='all' else 'site_D1'
        lookup=frame20(ROOT/'selected'/'kernel20.csv').set_index(['code','domain','weight'])
        for group,tags in [('avg5',TAGS20),('first2',FIRST),('check3',CHECK)]:
            calc={}
            for dom in DOMS:
                subset=raw[(raw.domain==dom)&raw.tag.isin(tags)]
                assert subset.groupby('uid').size().eq(len(tags)).all()
                photo=subset.groupby('uid',sort=True).mean(numeric_only=True)
                ct=photo.pop('n').to_numpy().astype(float)
                n=len(ct)
                assert (n,int(ct.sum()))=={('IDRiD','all'):(74,4498),('MAPLES','all'):(47,411),
                    ('IDRiD','oriented'):(72,659),('MAPLES','oriented'):(43,147)}[dom,scope]
                if group=='avg5':
                    denoms.append(dict(domain=dom,scope=scope,photos=n,points=int(sum(ct)),singletons=int(sum(ct==1)),
                          median=np.median(ct),min=int(ct.min()),max=int(ct.max()),max_fraction=ct.max()/ct.sum()))
                x=100*photo.to_numpy(float)
                W=draws20(n)
                for mode,u in [('photo',np.ones(n)),('point',ct)]:
                    est=(u@x)/u.sum()
                    draws=(W@(u[:,None]*x))/(W@u)[:,None]
                    loo=(u@x-u[:,None]*x)/(u.sum()-u)[:,None]
                    calc[dom,mode]=(est,draws)
                    for i,k in enumerate(photo.columns):
                        l,h=np.quantile(draws[:,i],[.025,.975])
                        if mode=='photo' and k in ('net','h_early_raw','h_early_vs_sham','h_E3_raw'):
                            row=lookup.loc[('kernel20_'+ep+'.'+k,dom,group)]
                            np.testing.assert_allclose([est[i],l,h],[row['mean'],row.lo,row.hi],atol=1.e-9,rtol=0)
                            replicated+=1
                        effects.append(dict(scope=scope,weight=group,mode=mode,metric=k,domain=dom,mean=est[i],lo=l,hi=h,
                                            min_leave1=loo[:,i].min(),max_leave1=loo[:,i].max()))
            for mode in ('photo','point'):
                av,d=calc[DOMS[0],mode];bv,e=calc[DOMS[1],mode]
                lo,hi=np.quantile(d-e,[.025,.975],axis=0)
                for k,v,l,h in zip(photo.columns,av-bv,lo,hi):
                    effects.append(dict(scope=scope,weight=group,mode=mode,metric=k,domain='IDRiD-MAPLES',mean=v,lo=l,hi=h))
    table=pd.DataFrame(effects)
    assert not table.duplicated(['scope','weight','mode','metric','domain']).any()
    save20(table,OUT/'domain_summary.csv')
    save20(pd.DataFrame(denoms),OUT/'denominators.csv')
    print('PASS domain checks',len(effects),'intervals, including',replicated,'equalities to original paired intervals')
if __name__=='__main__':main()
