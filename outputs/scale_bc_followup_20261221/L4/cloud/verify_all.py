"""Independent checks on raw arm grids, native and enlarged controls, and published anchors."""
from support import *
from bootstrap import digest
import hashlib
def verify():
    import five_recorded
    five_recorded.main()
    now=json.loads((ROOT/'available219/audit_inputs.json').read_text())
    assert now['commit']=='eb5d91efeb36bed8b55372d8a0d4ddf570fd04b1'
    assert now['paired']==219 and now['thin_points']==4909 and now['prior_affines']==82
    assert now['max_prior_affine_error']<1e-9
    assert all(digest(f)==sha for f,sha in CONFIG.values())
    roster=read('cohort');sites=read('sites_near')
    ids=set(roster.loc[roster.n>0,'uid']);oriented=set(sites.uid)
    assert len(ids)==121 and len(oriented)==115 and len(sites)==806
    counts=[];pub=[];joint=[]
    def document(t,k,path,n,eligible,condition,more=None):
        key=['uid']+condition
        assert len(t)==n and set(t.uid)==eligible and not t.duplicated(key).any(),k
        assert (t.groupby('uid').domain.nunique()==1).all()
        assert set(zip(t.uid,t.domain))<=set(zip(roster.uid,roster.domain))
        if 'D1' in t:
            assert ((t.D1>=0)&(t.D1<=1)&(t.D1>=t.D0-1e-9)&(t.used_fp<=np.floor(t.ring*0.015+1e-8))).all()
            assert np.isfinite(t[['D1','D0','used_fp','cut','auc']]).all().all()
            np.testing.assert_allclose(t.D1*t.n,np.rint(t.D1*t.n),atol=1e-8)
            assert (t.groupby('uid').n.first()==roster.set_index('uid').n.reindex(sorted(eligible))).all()
        if more:
            assert np.isfinite(t[more]).all().all()
        counts.append(dict(dataset=k,rows=len(t),images=len(eligible),sha256=digest(path)))
    full=csvread(RAW/'weights27.csv')
    document(full,'weights27',RAW/'weights27.csv',121*27*2,ids,['name','scale'],['dice','far_recall'])
    assert full.groupby('uid').size().eq(54).all() and set(full.name)=={''.join(x) for x in itertools.product('FIM',repeat=3)}
    cols=['tag','domain','series','metric','images','mean','lo','hi']
    for tag in TAGS:
        for k,n in [('signal_paths',64),('bands',34),('pitch_steps',37),('sampler',16)]:
            path=DATA/f'{k}_{tag}.csv';d=csvread(path);scope=oriented if k=='signal_paths' else ids
            document(d,k+'_'+tag,path,len(scope)*n,scope,['arm'])
            assert d.groupby('uid').size().eq(n).all() and set(d.tag)=={tag}
        path=DATA/f'lattice_extra_{tag}.csv'
        document(csvread(path),'lattice_'+tag,path,377*26*2,oriented,['site','arm','site_type'],['p','z'])
        for k,n,values,keys in [('ops_ring',115*72,['site_D1'],['arm']),('ops_local',806*2,['gap','erased'],['site','scale']),('derivative',806*6,['raw_z','gradient_gap','fd_small_gap'],['site','scale','state'])]:
            path=RAW/f'{k}_{tag}.csv'
            document(csvread(path),k+'_'+tag,path,n,oriented,keys,values)
        same=full[full.name==tag[0]*3].copy()
        for ds in ['IDRiD','MAPLES']:
            anchor=csvread(ROOT/'recorded219/data'/f'whole_{tag}.csv')
            anchor=anchor[(anchor.domain==ds)&anchor.arm.isin(['s1','s1.5'])&(anchor.n>0)].copy()
            anchor['scale']=anchor.arm.map({'s1':1.,'s1.5':1.5})
            overlap=anchor.merge(same[same.domain==ds],on=['uid','scale'],suffixes=('_recorded','_L4'),validate='1:1')
            assert len(overlap)==len(anchor)==(148 if ds=='IDRiD' else 94)
            for metric in ['D1','D0','dice']:
                v=overlap.pivot(index='uid',columns='scale',values=metric+'_L4')
                z=overlap.pivot(index='uid',columns='scale',values=metric+'_recorded')
                delta=100*((v[1.5]-v[1])-(z[1.5]-z[1]))
                joint.append(dict(tag=tag,domain=ds,metric=metric,images=len(v),gain_drift_pp=delta.mean(),changed=int((delta.abs()>1e-8).sum()),max_abs_pp=delta.abs().max()))
    def addref(src,ref,q,p,series,key,refseries,refkey):
        a=q[(q.series==series)&(q.metric==key)]
        b=p[(p.series==refseries)&(p.metric==refkey)]
        j=a.merge(b,on=['tag','domain'],suffixes=('_l4','_pr'),validate='1:1')
        assert len(j)==4,(series,key,refseries,refkey)
        for r in j.itertuples():
            pub.append(dict(tag=r.tag,domain=r.domain,study=src,source=ref,series=series,metric=key,
                n_l4=r.images_l4,n_pr=r.images_pr,estimate_l4=r.mean_l4,estimate_pr=r.mean_pr,
                nominal_difference_pp=r.mean_l4-r.mean_pr,same_cohort=r.domain=='IDRiD'))
    for nm,ref,link in [
        ('green','delivery',[('site_D1_delta',k,'site_D1_delta',k.replace('old_','')) for k in ['intact','erased','total','old_E3','old_E1']]),
        ('bands','bands',[('D1_E3',k,'D1_E3',k) for k in ['gain','total','extra','common','extra_remove']]),
        ('pitch','pitch',[('D1',k,'matched_D1',v) for k,v in [('all','total'),('zoom','regular'),('independent','separate'),('encoder','encoder'),('hops','hops'),('decoder','decoder')]])]:
        cur=csvread(SUM/(nm+'.csv'));old=csvread(ROOT/'reference/results'/(ref+'.csv'))
        for c in link:addref(nm,ref,cur,old,*c)
    refcheck=pd.DataFrame(pub);same=refcheck[refcheck.same_cohort]
    assert (same.n_l4==same.n_pr).all()
    write(refcheck,SUM/'pr26_anchors.csv')
    write(pd.DataFrame(joint),SUM/'hardware_replay.csv')
    write(pd.DataFrame(counts),SUM/'grid_audit.csv')
    # Compare headline effects to a separate image-level calculation and resampling implementation.
    primary=[]
    for tag in TAGS:
        points=csvread(RAW/'green_points.csv')
        for ds in ['IDRiD','MAPLES']:
            t=points[(points.tag==tag)&(points.domain==ds)].copy()
            t['direct']=(t.z_31-t.n_31)-(t.z_0-t.n_0)
            assert np.max(np.abs(t[['E0','E1','E2','E3','B']].sum(1)-t.direct))<1e-9
            z=t.groupby('uid',sort=True)[['direct','E3','E1']].mean()*100
            target=csvread(SUM/'green.csv')
            for k,x in [('total',z.direct),('E3',z.E3),('E1',z.E1),('E3minusE1',z.E3-z.E1)]:
                ref=target[(target['tag']==tag)&(target.domain==ds)&(target.series=='site_D1_delta')&(target.metric==k)].iloc[0]
                n=len(x)
                rng=np.random.default_rng(20261217+n)
                w=rng.multinomial(n,[1/n]*n,size=20000)
                lo,hi=np.quantile((w@x.to_numpy())/n,[.025,.975])
                np.testing.assert_allclose([x.mean(),lo,hi],[ref['mean'],ref.lo,ref.hi],atol=5e-5,rtol=0)
                primary.append(dict(tag=tag,domain=ds,metric=k,estimate=x.mean(),lo=lo,hi=hi))
    write(pd.DataFrame(primary),SUM/'independent_bootstrap.csv')
    print('anchored',same.groupby('study').nominal_difference_pp.apply(lambda v:v.abs().max()).to_dict(),flush=True)
    print(pd.DataFrame(joint).query("metric=='D1'").to_string(index=False),flush=True)
    save_audit('all',input_photos=219,weights=6,arm_tables=len(counts),checksums=True,reference_rows=len(pub),bootstrap_checks=len(primary),
               max_IDRiD_anchor_difference_pp=same.nominal_difference_pp.abs().max(),
               max_hardware_D1_gain_shift_pp=max(abs(r['gain_drift_pp']) for r in joint if r['metric']=='D1'))
if __name__=='__main__':verify()