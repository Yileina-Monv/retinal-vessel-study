"""Check local extra-pitch evidence and all 5 band interfaces, plus the two joint swaps."""
from support import *
def lattice():
    rows=[];tests=[]
    for tag in TAGS:
        a=read('lattice_extra_'+tag)
        s=read('sites_near').groupby('uid',sort=False).head(4)
        assert set(zip(a.uid,a.site))==set(zip(s.uid,s.site))
        assert len(a)==len(s)*2*26 and not a.duplicated(['uid','site','site_type','arm']).any()
        assert np.isfinite(a[['z','p']]).all().all() and a.p.between(0,1).all()
        tests.append(dict(tag=tag,observations=len(a),sites=len(s),arms=a.arm.nunique()))
        for ds,g in a.groupby('domain'):
            for name in ('z','p'):
                a0=g.pivot(index=['uid','site'],columns=['site_type','arm'],values=name)
                for roi,v in [('target',a0.t),('background',a0.b),('gap',a0.t-a0.b)]:
                    q=v.groupby(level='uid').mean()
                    def add(k,x):row(rows,tag,ds,roi+'_'+name,k,x,'logit' if name=='z' else 'pp',1 if name=='z' else 100)
                    add('all',q.G222-q.G333);add('independent',q.sep2-q.sep3)
                    add('zoom',q.zoom-q.native)
                    for key in ['early','deep','hop0','hop1','hop2','hop3','tail']:
                        x=q['3_'+key]-q.G333;y=q.G222-q['2_'+key]
                        add(key+'_only',x);add(key+'_remove',y);add(key+'_mean',.5*(x+y))
    combined('lattice',[pd.DataFrame(rows)],['gap_z'],['all','hop0_mean','hop1_mean','hop2_mean','hop3_mean'])
    save_audit('lattice',counts=tests)
def bands():
    groups=['E0','E1','E2','E3','B','all','E13']
    summary=[];detail=[];audit=[]
    for tag in TAGS:
        a=read('bands_'+tag)
        assert len(a)==121*34 and not a.duplicated(['uid','arm']).any()
        assert set(a.uid)==set(r['uid'] for r in ROSTER)
        testscores(a)
        s=read('signal_paths_'+tag)
        standard=s[s.edit==31].copy()
        standard['arm']=standard.scale+'_base'
        link=standard.merge(a,on=['uid','arm','domain','tag'],validate='1:1',suffixes=('_green','_band'))
        assert len(link)==230
        peak_delta=abs(link.D1_green-link.D1_band).max()
        assert peak_delta<1e-9
        audit.append(dict(tag=tag,rows=len(a),crosscheck=len(link),max_D1_gap=peak_delta))
        for ds,d in a.groupby('domain'):
            for metric in ['D1','D0','auc','D1_5','D1_30','fixed_D1','center_z','tail_z']:
                q=d.pivot(index='uid',columns='arm',values=metric)
                assert np.isfinite(q.values).all()
                n=q.n_base;t=q.z_base
                for group in groups:
                    def add(k,v):row(summary,tag,ds,metric+'_'+group,k,v,'logit' if metric.endswith('_z') else 'pp',1 if metric.endswith('_z') else 100)
                    u=q[group+'_native'];l=q[group+'_common'];h=q[group+'_detail']
                    extra=.5*(h-u+t-l);common=.5*(l-u+t-h)
                    np.testing.assert_allclose(extra+common,t-u,atol=1e-10)
                    np.testing.assert_allclose(t-n,(t-l)+(l-n),atol=1e-10)
                    for k,z in [('native',n),('zoom',t),('gain',t-n),('total',t-u),('extra_only',h-u),('extra_remove',t-l),
                                ('extra',extra),('common',common),('without_extra_gain',l-n),('lift_vs_native',u-n),
                                ('send_to_n',q[group+'_small']-n),('interaction',t-l-h+u)]:add(k,z)
                    if metric=='D1':
                        min5=d.groupby('uid').n.first()>=5
                        add('extra_remove_min5',(t-l)[min5])
                        detail.append(pd.DataFrame(dict(tag=tag,domain=ds,interface=group,extra=extra,common=common,total=t-u,loss=t-l,retained=l-n,gain=t-n)).reset_index())
    write(pd.concat(detail),RAW/'bands_images.csv')
    data=pd.DataFrame(summary)
    ref=csvread(LAB/'results/bands.csv').rename(columns={'mean':'prmean'})
    m=data.merge(ref[['tag','domain','series','metric','prmean']],on=['tag','domain','series','metric'],validate='1:1')
    assert len(m)>1500 and np.max(abs(m['mean']-m.prmean))<1e-8
    combined('bands',[data],['D1_all','D1_E3'],['gain','extra_remove','without_extra_gain'])
    save_audit('bands',counts=audit,interface_summaries=len(m))
if __name__=='__main__':
    if 'lattice' in sys.argv[1:]:lattice()
    if 'bands' in sys.argv[1:]:bands()