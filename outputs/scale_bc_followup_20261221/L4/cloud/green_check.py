"""Check all hits directly from point scores; compare the original grouping and all orders."""
from support import *
from real import shap_matrix
NAMES=['E0','E1','E2','E3','B']
BITS=[1,2,4,8,16]
w=fact(BITS)
np.testing.assert_allclose(w,shap_matrix(),atol=1e-13)
w0=fact([2,8,21])
samples=[];audit=[];records=[];complete=[]
def run(tag):
    a=read('signal_paths_'+tag)
    assert set(a.tag)=={tag} and len(a)==115*64 and not a.duplicated(['uid','scale','edit']).any()
    testscores(a)
    si=read('sites_near')
    assert set(a.uid)==set(si.uid) and len(si)==806
    assert set(a.scale)==set('nz') and set(a.edit)==set(range(32))
    nh=0
    for uid,d in a.groupby('uid'):
        assert len(d)==64
        with np.load(CACHE/'signal_paths'/tag/(uid+'.npz'),allow_pickle=False) as z:
            sel=z['pick'];pos=z['pos'];targets=z['targets'];cuts=z['cut'];arms=z['arms'].tolist()
            assert len(np.unique(sel))==len(sel) and targets.shape==(64,2,len(pos))
            assert np.isfinite(targets).all() and np.isfinite(cuts).all()
            assert arms==['n_'+str(i) for i in range(32)]+['z_'+str(i) for i in range(32)]
            np.testing.assert_array_equal(pos[sel],si[si.uid==uid].sort_values('site')[['y','x']].values)
            h=targets>cuts[:,None,None]
            np.testing.assert_allclose(d.cut,cuts,rtol=0,atol=1e-12)
            for j,k in enumerate(['D0','D1']):
                np.testing.assert_allclose(d['site_'+k],h[:,j,sel].mean(1),rtol=0,atol=1e-10)
                np.testing.assert_allclose(d[k],h[:,j].mean(1),rtol=0,atol=1e-10)
            frozen=targets[:,1]>np.repeat(cuts[[31,63]],32)[:,None]
            np.testing.assert_allclose(frozen[:,sel].mean(1),d.unchanged_cut_D1,rtol=0,atol=1e-10)
            nh+=h.size
            dst=h[:,1,sel].astype('i1')
            q=dst[32:]-dst[:32]
            avg=q.T@w
            np.testing.assert_allclose(avg.sum(1),q[-1]-q[0],atol=1e-12)
            for j,l in enumerate(avg):
                records.append(dict(tag=tag,domain=d.domain.iloc[0],uid=uid,site=j,**dict(zip(arms,dst[:,j])),**dict(zip(NAMES,l))))
    for ds,g in a.groupby('domain'):
        site_n=g.groupby('uid').sites.first()
        meta=dict(tag=tag,domain=ds,images=len(site_n),sites=int(site_n.sum()))
        audit.append(meta)
        for metric in ['site_D1','D1','site_D0','D0','unchanged_cut_D1','other_D1','peak_margin','auc','tail_z']:
            m=g.pivot(index='uid',columns=['scale','edit'],values=metric)
            if metric!='other_D1':assert not m.isna().any().any()
            m=m.dropna()
            for mode,f in [('n',m.n),('z',m.z),('delta',m.z-m.n)]:
                v=f.reindex(columns=range(32))
                assert np.isfinite(v.values).all()
                z=decomp(v,BITS,NAMES)
                old=pd.DataFrame(v.values@w0,index=v.index,columns=['E1','E3','others'])
                np.testing.assert_allclose(old.sum(1),z.sum(1),atol=1e-10)
                def add(key,t):
                    logit=metric in ['peak_margin','tail_z']
                    row(samples,tag,ds,metric+'_'+mode,key,t,'logit' if logit else 'pp',1 if logit else 100)
                add('erased',v[0]);add('intact',v[31]);add('total',v[31]-v[0])
                for k,b in zip(NAMES,BITS):
                    add(k,z[k]);add(k+'_only',v[b]-v[0]);add(k+'_remove',v[31]-v[31-b])
                add('E3minusE1',z.E3-z.E1)
                add('E3minusRest',z.E3-z[['E0','E1','E2','B']].sum(1))
                for k in ['E1','E3']:
                    add('old_'+k,old[k]);add('new_minus_old_'+k,z[k]-old[k])
                if mode=='delta' and metric in ['site_D1','D1','site_D0']:
                    for k in ['E3','E1']:
                        u=z[k][site_n.reindex(v.index)>=5]
                        if len(u):add(k+'_min5sites',u)
                    complete.append(z.assign(tag=tag,domain=ds,endpoint=metric,erased=v[0],intact=v[31],old_E3=old.E3,old_E1=old.E1).reset_index())
    print('checked',tag,len(a),nh,flush=True)
    return nh
if __name__=='__main__':
    n=sum(run(t) for t in TAGS)
    write(pd.DataFrame(records),RAW/'green_points.csv')
    write(pd.concat(complete,ignore_index=True),RAW/'green_images.csv')
    combined('green',[pd.DataFrame(samples)],['site_D1_delta'],['total','E3','E1','E3minusE1','old_E3'])
    save_audit('green',checks=int(n),observations=115*2*2*32,scales=2,combinations=32,orders=120,per_group=audit,complete=True)