"""After the 5-weight matched-content experiment. Compute same-point overlap, not joint interventions."""
from photo20 import *
from effect20 import archives
from itertools import product
OUT=BASE/'continuation'/'summary'/'overlap21'
DPE=[''.join(b) for b in product('01',repeat=3)]
TRIALS=['local','real','shift','perm','both']
def results(tag):
    data={};counts=[];detail=[];simple=[]
    for stage in ('readout20','phase20','content20'):
        for ident,rec,hits,ts,names,pick in archives(stage,tag):
            if not len(pick):continue
            uid=ident['uid']
            entry=data.setdefault(uid,dict(ident=ident,pick=pick,H={},W={},C={}))
            assert entry['ident']==ident and np.array_equal(pick,entry['pick'])
            for i,arm in enumerate(names):
                if arm.split('_',1)[1] not in TRIALS+['orig','pool','direct']:continue
                s=ts[i][:,pick]
                h=hits[i,1][pick]
                t=rec[arm]['cut']
                H,W,C=(entry[k] for k in ('H','W','C'))
                if arm in H:
                    np.testing.assert_array_equal(h,H[arm])
                    np.testing.assert_array_equal(s,W[arm])
                    assert C[arm]==t
                H[arm],W[arm],C[arm]=h,s,t
    assert len(data)==115 and sum(len(v['pick']) for v in data.values())==806
    for _,v in sorted(data.items()):
        obj,H,W,C=(v[k] for k in ('ident','H','W','C'))
        z,h=H['z_orig'],H['h_orig']
        d,p,e=[H['h_'+k] for k in ('direct','pool','local')]
        L=z&~h
        R=L&~d&~p
        T=R&H['z_direct']&H['z_pool']
        states=4*d.astype(int)+2*p.astype(int)+e
        info=dict(**obj,targets=len(L),L=int(L.sum()),R=int(R.sum()),T=int(T.sum()))
        for k in DPE:info['dpe_'+k]=int(((states==int(k,2))&L).sum())
        assert sum(info['dpe_'+k] for k in DPE)==info['L']
        assert info['R']==info['dpe_000']+info['dpe_001']
        assert info['T']<=info['R']<=info['L']
        b=dict(**obj,n=len(L),net=mm20(h)-mm20(z),lost=mm20(L))
        for k in DPE:b['dpe_'+k]=mm20((states==int(k,2))[L])
        if L.any():np.testing.assert_allclose(sum(b['dpe_'+k] for k in DPE),1,rtol=0,atol=1.e-12)
        for key,mask in [('R',R),('T',T),('direct',d),('pool',p),('either',d|p),('local',e),('local_only',e&R),
                         ('local_only_reverse',e&R&~H['z_local']),('real_only',H['h_real']&R),
                         ('real_only_reverse',H['h_real']&R&~H['z_real'])]:
            b[key+'_of_L']=mm20(mask[L])
        for scope,mask in [('L',L),('R',R),('T',T)]:
            a=dict(**obj,subset=scope,n=int(mask.sum()))
            for trial in TRIALS:
                yh,yz=H['h_'+trial],H['z_'+trial]
                a[trial+'_saved']=mm20(yh[mask])
                a[trial+'_reverse']=mm20(~yz[mask])
                a[trial+'_both']=mm20((yh&~yz)[mask])
                info[scope+'_'+trial+'_saved']=int((mask&yh).sum())
                info[scope+'_'+trial+'_both']=int((mask&yh&~yz).sum())
            for other in ['shift','perm','both']:
                for k in ['saved','both']:
                    a['over_'+other+'_'+k]=a['real_'+k]-a[other+'_'+k]
            if mask.any():
                assert all(a[k+'_both']<=min(a[k+'_saved'],a[k+'_reverse']) for k in TRIALS)
            detail.append(a)
        for arm in 'zh':
            src=arm+'_orig'
            target=arm+'_real'
            for k in ['orig','shift','perm','both']:
                ref=arm+'_'+k
                key=arm+'_vs_'+k
                b[key+'_rate']=mm20(H[target])-mm20(H[ref])
                b[key+'_fixed']=mm20(W[target][1]>C[src])-mm20(W[ref][1]>C[src])
                for j in [0,1]:
                    b[key+'_prob'+str(j)]=mm20(W[target][j]-W[ref][j])
        simple.append(b);counts.append(info)
    return simple,detail,counts
def aggregate(t,levels,cols):
    out=[aggregate20(t,levels,cols)]
    for dom,tags in [('IDRiD',['M27','M28']),('MAPLES',['I27','I28','I29'])]:
        x=t[t.domain.eq(dom)&t.tag.isin(tags)]
        for keys,g in x.groupby(levels+['domain'],sort=True):
            if not isinstance(keys,tuple):keys=(keys,)
            assert (g.groupby('uid').size()==len(tags)).all()
            values=g.groupby('uid',sort=True)[cols].mean()
            out.append(pd.DataFrame(describe20(values,cols,dict(**dict(zip(levels+['domain'],keys)),weight='other_source',unit='pp'))))
    return pd.concat(out,ignore_index=True)
def main():
    simple=[];detail=[];counts=[]
    for tag in TAGS20:
        a,b,c=results(tag)
        simple+=a;detail+=b;counts+=c
    x,y,f=map(pd.DataFrame,(simple,detail,counts))
    assert len(x)==len(f)==575 and len(y)==1725
    # Reconcile independent subset counts and rescues with the earlier summary generated before this code.
    prev=frame20(OUT.parent/'content20'/'by_point_group.csv').query("scope == 'oriented'").set_index(['tag','domain','uid']).sort_index()
    z=f.set_index(['tag','domain','uid']).sort_index()
    assert z.index.equals(prev.index)
    for a,b in [('L','n_lost')]+[('L_'+t+'_saved','num_'+t+'_rescued') for t in TRIALS]:
        np.testing.assert_array_equal(z[a],prev[b])
    q=y[y.subset.eq('L')].set_index(['tag','domain','uid']).sort_index()
    for trial in TRIALS:
        for a,b in [('saved','rel_l'),('both','both_l')]:
            np.testing.assert_allclose(q[trial+'_'+a],prev[trial+'_'+b],atol=1.e-12,equal_nan=True)
    save20(f,OUT/'counts_by_photo.csv')
    counts=f.groupby(['domain','tag'],as_index=False).sum(numeric_only=True)
    save20(counts,OUT/'counts.csv')
    print(counts.groupby('domain')[['targets','L','R','T','dpe_001','R_real_saved','R_local_both','R_real_both']].sum().to_string())
    for tab,name,lev in [(x,'overlap',[]),(y,'conditional',['subset'])]:
        cols=[c for c in tab if c not in lev+['uid','tag','domain','n']]
        save20(tab,OUT/(name+'_by_photo.csv'))
        res=aggregate(tab,lev,cols)
        assert not res.duplicated(lev+['weight','domain','metric']).any()
        if name=='overlap':
            chk=res[res.metric.isin(['dpe_'+k for k in DPE])].groupby(['domain','weight'])['mean'].sum()
            np.testing.assert_allclose(chk,100,atol=1.e-9,rtol=0)
        save20(res,OUT/(name+'_summary.csv'))
        print(name,len(tab),len(res))
    print('PASS same-site audit, all memberships, raw counts, 8-mode partition, earlier estimates')
if __name__=='__main__':main()
