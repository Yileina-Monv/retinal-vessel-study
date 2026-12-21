"""Exploratory bridge from the PR's 377 local examples to the exact same points in ring inference."""
from support import *
from scipy.stats import spearmanr
def main():
    from real import sites
    ls={k:v[:4] for k,v in sites('near').items()}
    assert sum(map(len,ls.values()))==377
    per=[];out=[];agree=[]
    for tag in TAGS:
        a=read('pitch_steps_'+tag)
        b=read('lattice_extra_'+tag)
        for uid,pts in ls.items():
            g=a[a.uid==uid].set_index('arm')
            z=b[b.uid==uid].pivot(index='site',columns=['site_type','arm'],values='z')
            gap=z.t-z.b
            with np.load(CACHE/'pitch_steps'/tag/(uid+'.npz'),allow_pickle=False) as f:
                p=f['pos']
                m={tuple(x):j for j,x in enumerate(p)}
                ix=[m[r['y'],r['x']] for r in pts]
                keys=f['arms'].tolist()
                assert len(keys)==37 and set(keys)==set(g.index)
                g=g.loc[keys]
                t=f['targets']
                assert np.isfinite(t).all()
                y=t[:,1,:]>g.cut.to_numpy()[:,None]
                np.testing.assert_allclose(y.mean(1),g.D1.values,atol=1e-10)
                raw=pd.DataFrame(t[:,1,ix].T,columns=keys)
                hit=pd.DataFrame(y[:,ix].T.astype(float),columns=keys)
                for j in range(4):
                    c3=f'b3_pair{j}';c2=f'b2_pair{j}'
                    def trend(v):return .5*(v[c3]-v['G333']+v['G222']-v[c2])
                    local=.5*(gap[f'3_hop{j}']-gap.G333+gap.G222-gap[f'2_hop{j}'])
                    fixed=.5*((raw[c3]>g.cut.G333).astype(float)-hit.G333+hit.G222-(raw[c2]>g.cut.G222).astype(float))
                    for i,r in enumerate(pts):
                        per.append(dict(tag=tag,domain=r['domain'],uid=uid,site=r['site'],hop=j,local=local.loc[r['site']],
                            matched=trend(hit).iat[i],matched_fixed=fixed.iat[i],all=trend(g.D1),peak=trend(raw).iat[i]))
        t=pd.DataFrame(per)
        for ds,d in t[t.tag==tag].groupby('domain'):
            w=d.groupby(['uid','hop'])[['local','matched','matched_fixed','all','peak']].mean().unstack()
            for metric in ['local','matched','matched_fixed','all','peak']:
                scale=1 if metric=='local' else 100
                unit='logit' if scale==1 else 'pp'
                for hop in range(4):
                    row(out,tag,ds,metric,'H'+str(hop),w[metric][hop],unit,scale)
                row(out,tag,ds,metric,'H3minusH1',w[metric][3]-w[metric][1],unit,scale)
            for j in range(4):
                for key in ['matched','all']:
                    u=w.local[j];v=w[key][j]
                    agree.append(dict(tag=tag,domain=ds,endpoint=key,hop=j,images=len(u),changed=int((v.abs()>1e-9).sum()),
                                      rho=spearmanr(u,v).statistic if v.std()>1e-9 else np.nan))
    result=pd.DataFrame(out)
    loc=csvread(SUM/'lattice.csv')
    for j in range(4):
        f=result.query("series=='local' and metric==@key",local_dict={'key':'H'+str(j)}).sort_values(['tag','domain'])
        u=loc[(loc.series=='gap_z')&(loc.metric==f'hop{j}_mean')].sort_values(['tag','domain'])
        np.testing.assert_allclose(f['mean'],u['mean'],atol=1e-8)
    write(pd.DataFrame(per),RAW/'matched_sites.csv')
    write(pd.DataFrame(agree),SUM/'pitch_agreement.csv')
    combined('pitch_link',[result],['local','matched','all'],['H3minusH1'])
    save_audit('pitch_link',same_sites=377,images=115,weights=2,paired=True,exploratory_after_local=True)
if __name__=='__main__':main()